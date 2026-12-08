# Adapted from the original TRACER experiment source; see docs/method.md.
"""TRAIN-only reward/state and detached-credit utilities for CoT120 four-role RL.

No torch, model, network or training side effects. Historical parsers/scorers
remain unchanged. The default species resolver is the content-v2 resolver;
explicit image overrides are scoped to this TRAIN scorer instance only.
"""
from __future__ import annotations

from collections import Counter
import copy
import hashlib
import json
import math
from pathlib import Path
import re

from .answer_parser import extract_final_content, PARSER_REVISION
from .identity import Resolver, key
from . import actions as actions
from .action_utils import stable_seed, token_boundary, rank_probe, fork_value

RANKS = actions.RANKS
CORE_RANKS = ("order", "family", "genus", "species")
REVERSE = tuple(reversed(RANKS))
REVISION = "cot120_fourrole_signed_prefix_pair8_v1"
WEIGHTS = {"order": .05, "family": .10, "genus": .15, "species": .20}
DEFAULT_COSTS = {"revision": .01, "redundant": .01, "false_keep": .02,
                 "invalid": .05, "incomplete": .10}
BASES = {"image", "taxonomy", "both"}
VERDICTS = {"keep", "conflict", "uncertain", "defer"}
LATIN = re.compile(r"[A-Z][A-Za-z-]+ [a-z][A-Za-z-]+(?: [a-z][A-Za-z-]+)?")


def _read(value):
    if isinstance(value, (str, Path)):
        return json.loads(Path(value).read_text(encoding="utf-8-sig"))
    return copy.deepcopy(value)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _finite(values):
    result = [float(v) for v in values]
    _require(all(math.isfinite(v) for v in result), "Nonfinite reward/advantage")
    return result


def pair_loo(returns):
    values = _finite(returns)
    _require(len(values) == 8, "One pair UID requires exactly eight factual returns")
    total = sum(values)
    return [v - (total-v)/7 for v in values]


pairloo = pair_loo
loo = pair_loo


def signed_difference(actual, comparator):
    """Both inputs are complete branch returns, already including action costs."""
    a, b = _finite(actual), _finite(comparator)
    _require(len(a) == len(b) and len(a) > 0, "Equal positive branch sample counts required")
    differences = [x-y for x,y in zip(a,b)]
    mean = sum(differences)/len(differences)
    variance = (sum((d-mean)**2 for d in differences)/(len(differences)-1)
                if len(differences) > 1 else None)
    return dict(value=mean, differences=differences, sample_variance=variance,
                standard_error=math.sqrt(variance/len(differences)) if variance is not None else None,
                M=len(differences), mean_centered=False, action_costs_already_in_returns=True)


def branch_difference(actual_reports, comparator_reports):
    def reward(value):
        return value["total_reward"] if isinstance(value, dict) else value
    return signed_difference([reward(r) for r in actual_reports],
                             [reward(r) for r in comparator_reports])


def assign_credit(length, global_advantage, span=None, local_credit=None):
    _require(type(length) is int and length >= 0, "Invalid actor token length")
    values = [float(global_advantage)]*length
    _finite(values)
    if span is not None:
        a,b = span
        _require(0 <= a < b <= length and local_credit is not None, "Invalid selected macro token span")
        _finite([local_credit])
        values[a:b] = [float(local_credit)]*(b-a)
    return values


def reward_to_go(sequence):
    rewards = _finite(sequence)
    result = [0.]*len(rewards)
    total = 0.
    for i in range(len(rewards)-1,-1,-1):
        total += rewards[i]
        result[i] = total
    return result


class FourRoleScorer:
    def __init__(self, taxonomy_path, alias_path, annotation_overrides=None,
                 costs=None, weights=None, require_final_review=True):
        self.taxonomy = _read(taxonomy_path)
        self.aliases = _read(alias_path) if alias_path is not None else {"aliases":[]}
        self.resolver = Resolver(self.taxonomy, self.aliases)
        self.classes = {int(c["class_id"]):c for c in self.taxonomy["classes"]}
        self.costs = dict(DEFAULT_COSTS)
        if costs:
            _require(set(costs) <= set(self.costs), "Unknown cost key")
            self.costs.update(costs)
        self.weights = dict(WEIGHTS if weights is None else weights)
        _require(set(self.weights) == set(CORE_RANKS), "Fixed OFGS weights required")
        _require(all(math.isfinite(float(v)) and v >= 0 for v in self.weights.values())
                 and sum(self.weights.values()) <= .5 + 1e-12, "Node weights must be fixed, nonnegative, sum<=.5")
        _require(all(math.isfinite(float(v)) and v >= 0 for v in self.costs.values()), "Invalid cost")
        self.require_final_review = bool(require_final_review)
        obj = _read(annotation_overrides) if annotation_overrides is not None else []
        entries = obj.get("annotations", obj.get("rows", [])) if isinstance(obj, dict) else obj
        _require(isinstance(entries, list), "Annotation sidecar requires annotations list")
        self.overrides = {}
        for entry in entries:
            iid,cid = int(entry["image_id"]),int(entry["class_id"])
            _require(iid not in self.overrides, "Repeated image annotation")
            _require(cid in self.classes, "Unknown override class")
            _require(entry.get("scope", "").lower() not in ("global","evaluation","all_images"), "TRAIN image overrides cannot be global")
            species = entry.get("scientific_name", entry.get("canonical_identity"))
            if species:
                _require(bool(LATIN.fullmatch(species.strip())) or
                         (cid == 171 and species == "Myrtle Warbler"), "Override leaf is not an explicit scientific/group identity")
            self.overrides[iid] = entry

    def _context(self, class_id, image_id=None):
        cid = int(class_id)
        cl = self.classes[cid]
        override = self.overrides.get(int(image_id)) if image_id is not None else None
        if override:
            _require(int(override["class_id"]) == cid, "Image annotation class mismatch")
        truth = {**self.taxonomy["constant_context"], **cl["labels"]}
        mask = {r:True for r in RANKS[:3]}
        mask.update(cl["rank_mask"])
        mask["species"] = True
        if override:
            truth.update(override.get("rank_overrides", {}))
            supplied = override.get("known_rank_mask", {})
            _require(set(supplied) <= set(RANKS) and all(type(v) is bool for v in supplied.values()),
                     "Invalid override known mask")
            mask.update(supplied)
        # C091's unresolved genus is not inferred from the binomial sidecar.
        if cid == 91:
            mask["genus"] = False
            truth["genus"] = None
        return cl,truth,mask,override

    def _species(self, value, genus=None, override=None):
        observed = self.resolver.resolve(value,genus) if value is not None else {
            "status":"missing_or_unspecified","identities":[],"rule":None,"observed":value}
        if override and override.get("scientific_name",override.get("canonical_identity")):
            canonical = override.get("scientific_name",override.get("canonical_identity"))
            accepted = {key(canonical)}
            accepted.update(key(x) for x in override.get("aliases", []) if isinstance(x,str))
            candidate = key(value)
            if isinstance(value,str) and isinstance(genus,str):
                if re.fullmatch(r"[a-z][A-Za-z-]*",value.strip()):
                    candidate = key(genus.strip()+" "+value.strip())
                elif re.fullmatch(r"[A-Za-z]\.\s*[a-z][A-Za-z-]*",value.strip()):
                    initial,epithet = value.strip().split(".",1)
                    if genus.strip().casefold().startswith(initial.casefold()):
                        candidate = key(genus.strip()+" "+epithet.strip())
            if candidate in accepted:
                return dict(status="resolved",identities=[key(canonical)],
                            rule="TRAIN_image_scoped_annotation",observed=value)
        return observed

    def _species_correct(self, value, genus, cid, override):
        resolution = self._species(value,genus,override)
        if override and override.get("scientific_name",override.get("canonical_identity")):
            accepted = {key(override.get("scientific_name",override.get("canonical_identity")))}
        else:
            accepted = self.resolver.class_identities[int(cid)]
        return (resolution.get("status") == "resolved"
                and len(resolution.get("identities",[])) == 1
                and resolution["identities"][0] in accepted),resolution

    def _value_key(self, rank, value, values, override):
        if rank == "species":
            resolved = self._species(value,values.get("genus"),override)
            if resolved.get("status") == "resolved" and len(resolved.get("identities",[])) == 1:
                return ("species_identity",resolved["identities"][0])
        return ("literal",key(value))

    def _same(self, rank, a, b, values, override):
        return self._value_key(rank,a,values,override) == self._value_key(rank,b,values,override)

    def known_target_info(self, class_id, image_id=None):
        cl,truth,mask,override = self._context(class_id,image_id)
        targets = {r:truth.get(r) for r in CORE_RANKS if r != "species" and mask[r]}
        refs = sorted({ref["scientific_name"] for ref in cl.get("reference_taxa",[])
                       if ref.get("scientific_name")})
        species = (override.get("scientific_name",override.get("canonical_identity"))
                   if override else None)
        leaf_type = (override or {}).get("leaf_type","species")
        if int(class_id) == 171:
            # Explicit user-approved narrow common-group convention. Do not
            # turn a name-derived trinomial into image-level subspecies GT.
            species = "Myrtle Warbler"
            leaf_type = "subspecies_group"
        elif not species and len(refs) == 1:
            species = refs[0]
        if species and mask["species"]:
            _require(bool(LATIN.fullmatch(species)) or
                     (int(class_id) == 171 and species == "Myrtle Warbler"),
                     "Refusing a legacy English species label as a scientific field target")
            targets["species"] = species
        field_mask = {r:mask[r] and bool(targets.get(r)) for r in CORE_RANKS}
        return dict(targets=targets, known_targets=targets, known_rank_mask=mask,
                    field_known_mask=field_mask, leaf_type=leaf_type,
                    unresolved_scientific_species_scope=not bool(species),
                    accepted_reference_scientific_names=refs,
                    reference_scope=cl.get("reference_scope"),
                    annotation_scope=(override or {}).get("scope","frozen_content_v2_reference_scope"),
                    image_override=copy.deepcopy(override))

    def known_targets(self, class_id, image_id=None):
        return self.known_target_info(class_id,image_id)["targets"]

    def _new_state(self):
        return dict(values={r:None for r in RANKS},versions={r:0 for r in RANKS},
                    submitted=[],pending=[],stamps={},checked_contexts=set(),uncertain=[])

    def _snapshot(self,state):
        result = {k:copy.deepcopy(v) for k,v in state.items() if k != "checked_contexts"}
        return result

    def _valid(self,state,rank):
        if rank not in state["submitted"] or rank in state["pending"]:
            return False
        ancestors = RANKS[:RANKS.index(rank)]
        if state["stamps"].get(rank) != tuple(state["versions"][a] for a in ancestors):
            return False
        # Unknown annotations do not remove these structural dependencies.
        return all(a in state["submitted"] and a not in state["pending"]
                   and state["stamps"].get(a) == tuple(state["versions"][b] for b in RANKS[:RANKS.index(a)])
                   for a in ancestors)

    def _correct(self, values, cid, truth,mask,override):
        out = {}
        for r in RANKS:
            if not mask[r]:
                out[r] = None
            elif r == "species":
                out[r] = self._species_correct(values.get(r),values.get("genus"),cid,override)[0]
            else:
                out[r] = key(values.get(r)) is not None and key(values.get(r)) == key(truth.get(r))
        return out

    def _phi(self,state,cid,truth,mask,override):
        correct = self._correct(state["values"],cid,truth,mask,override)
        prefix = True
        phi = 0.
        for rank in CORE_RANKS:
            if not mask[rank]:
                continue
            prefix = prefix and correct[rank] is True and self._valid(state,rank)
            if prefix:
                phi += self.weights[rank]
        return phi,correct

    def _events(self,raw):
        start = raw.find("<think>")
        start = start + len("<think>") if start >= 0 else 0
        close = raw.find("</think>",start)
        answer = raw.find("<answer>",start)
        end = close if close >= 0 else (answer if answer >= 0 else len(raw))
        found = list(actions.EVENT.finditer(raw,start,end))
        errors = []
        starts = {m.start() for m in found}
        for opened in actions.OPEN.finditer(raw):
            if opened.start() not in starts:
                errors.append("malformed_or_outside_event_at_"+str(opened.start()))
        events=[];previous=start
        for index,match in enumerate(found):
            try:
                payload = actions._json(match["body"])
            except (ValueError,TypeError):
                payload = None
            events.append(dict(event_index=index,kind=match["tag"],tag=match["tag"],
                rank=match["rank"],payload=payload,start=match.start(),end=match.end(),
                analysis_start=previous,macro_start=previous,macro_end=match.end()))
            previous=match.end()
        for tag in re.finditer(r"</?([A-Za-z_][A-Za-z_0-9-]*)\b[^>]*>",raw[start:end]):
            if tag[1] not in actions.KINDS:
                errors.append("unsupported_think_tag:"+tag[1])
        return events,errors

    def _replay(self,raw,cid,image_id=None):
        cl,truth,mask,override = self._context(cid,image_id)
        state=self._new_state();ledger=[];cost_counts=Counter()
        events,errors=self._events(raw)
        for event in events:
            pre=self._snapshot(state);before,raw_correct_before=self._phi(state,cid,truth,mask,override)
            rank,kind,payload=event["rank"],event["kind"],event["payload"]
            local_errors=[];changes=Counter();genuine=False;equivalent=False;redundant=False
            valid_schema = (rank in RANKS and isinstance(payload,dict))
            if valid_schema and kind == "taxon_detection":
                valid_schema = set(payload)=={"value"}
            elif valid_schema and kind == "taxon_revision":
                valid_schema = set(payload)=={"value","basis"} and payload["basis"] in BASES
            elif valid_schema and kind == "taxon_check":
                valid_schema = (set(payload)=={"verdict","basis"} and payload["basis"] in BASES
                                and payload["verdict"] in VERDICTS)
            if valid_schema and kind != "taxon_check":
                v=payload["value"]
                valid_schema = v is None or isinstance(v,str) and bool(v.strip())
            if not valid_schema:
                local_errors.append("invalid_event_schema")
            else:
                ancestors=RANKS[:RANKS.index(rank)]
                descendants=RANKS[RANKS.index(rank)+1:]
                if kind in ("taxon_detection","taxon_revision"):
                    value=payload["value"]
                    had=rank in state["submitted"]
                    equivalent=had and self._same(rank,state["values"][rank],value,state["values"],override)
                    if kind == "taxon_revision" and not had:
                        local_errors.append("revision_without_prior_submission")
                    elif kind == "taxon_detection" and had and not equivalent:
                        local_errors.append("implicit_change_requires_revision")
                    else:
                        if any(a not in state["submitted"] for a in ancestors):
                            local_errors.append("ancestor_not_submitted")
                        if had and equivalent:
                            redundant=True
                            changes["redundant"]+=1
                            # Representation-only changes never bump versions.
                            state["values"][rank]=value
                        else:
                            genuine=had
                            state["values"][rank]=value
                            state["versions"][rank]+=1
                            if not had:
                                state["submitted"].append(rank)
                            else:
                                changes["revision"]+=1
                                state["pending"]=list(set(state["pending"]) | {
                                    d for d in descendants if d in state["submitted"]})
                            state["pending"]=[r for r in state["pending"] if r!=rank]
                            state["stamps"][rank]=tuple(state["versions"][a] for a in ancestors)
                else:
                    verdict=payload["verdict"]
                    if rank not in state["submitted"]:
                        local_errors.append("check_without_prior_submission")
                    else:
                        context=(rank,tuple(state["versions"][r] for r in RANKS),payload["basis"])
                        if context in state["checked_contexts"]:
                            redundant=True;changes["redundant"]+=1
                        state["checked_contexts"].add(context)
                        if verdict == "keep" and mask[rank] and raw_correct_before[rank] is False:
                            changes["false_keep"]+=1
                        if verdict == "conflict":
                            state["pending"]=list(set(state["pending"])|{rank})
                        else:
                            state["pending"]=[r for r in state["pending"] if r!=rank]
                            state["stamps"][rank]=tuple(state["versions"][a] for a in ancestors)
                        state["uncertain"]=[r for r in state["uncertain"] if r!=rank]
                        if verdict in ("uncertain","defer"):
                            state["uncertain"].append(rank)
            state["submitted"].sort(key=RANKS.index)
            state["pending"].sort(key=RANKS.index)
            state["uncertain"].sort(key=RANKS.index)
            after,raw_correct_after=self._phi(state,cid,truth,mask,override)
            event_cost=sum(self.costs[k]*n for k,n in changes.items())
            cost_counts.update(changes)
            errors.extend("event_"+str(event["event_index"])+":"+e for e in local_errors)
            item={**event,"pre_state":pre,"post_state":self._snapshot(state),
                  "phi_before":before,"phi_after":after,"node_reward":after-before,
                  "event_cost":event_cost,"cost_counts":dict(changes),
                  "reward":after-before-event_cost,"genuine_revision":genuine,
                  "equivalent_value_change":equivalent,"redundant":redundant,
                  "rank_correct_before":raw_correct_before,"rank_correct_after":raw_correct_after,
                  "errors":local_errors}
            ledger.append(item)
        return dict(state=state,ledger=ledger,errors=errors,cost_counts=cost_counts,
                    context=(cl,truth,mask,override))

    def prefix_report(self,raw_prefix,cid,image_id=None):
        replay=self._replay(raw_prefix,int(cid),image_id)
        _,truth,mask,override=replay["context"]
        phi,correct=self._phi(replay["state"],int(cid),truth,mask,override)
        return dict(valid=not replay["errors"],errors=replay["errors"],
                    state=self._snapshot(replay["state"]),phi=phi,rank_correct=correct,
                    ledger=replay["ledger"],past_reward=sum(e["reward"] for e in replay["ledger"]),
                    cost_counts=dict(replay["cost_counts"]),known_rank_mask=mask,
                    prefix_sha256=hashlib.sha256(raw_prefix.encode("utf-8")).hexdigest(),
                    terminal_settlement_applied=False)

    baseline_prefix=prefix_report

    def _chain(self,ledger,state):
        species=[i for i,e in enumerate(ledger) if e["rank"]=="species" and
                 (e["kind"]=="taxon_detection" and not e["redundant"] or e["genuine_revision"])]
        if not species:
            return dict(valid=False,species_image_check=None,reverse_checks=[],reason="no_species_commitment")
        anchor=species[-1];versions=state["versions"]
        image_check=None;chain=[]
        for i,e in enumerate(ledger):
            if i<=anchor or e["errors"] or e["kind"]!="taxon_check":
                continue
            payload=e["payload"]
            if payload["verdict"]=="conflict" or e["pre_state"]["versions"]!=versions:
                continue
            if image_check is None:
                if e["rank"]=="species" and payload["basis"] in ("image","both"):
                    image_check=i
            elif (len(chain)<6 and e["rank"]==REVERSE[1:][len(chain)]
                  and payload["basis"] in ("taxonomy","both")):
                chain.append(i)
        return dict(valid=image_check is not None and len(chain)==6,
                    species_image_check=image_check,reverse_checks=chain,
                    diagnostic_only_not_visual_truth=True)

    def score(self,raw,cid,image_id=None,**unused):
        _require(isinstance(raw,str),"Completion must be text")
        cid=int(cid)
        replay=self._replay(raw,cid,image_id)
        cl,truth,mask,override=replay["context"]
        parsed=extract_final_content(raw)
        complete=bool(parsed["json_object_valid"])
        final=parsed["parsed_answer"] if complete else {}
        final_correct=self._correct(final,cid,truth,mask,override)
        leaf=bool(complete and final_correct["species"])
        hca_eligible=all(mask[r] for r in CORE_RANKS)
        hca=bool(complete and hca_eligible and all(final_correct[r] is True for r in CORE_RANKS))
        errors=list(replay["errors"])
        state=replay["state"]
        endpoint=copy.deepcopy(state)
        endpoint["checked_contexts"]=set()
        mismatches=[]
        if complete:
            if set(final)!=set(RANKS) or any(v is not None and
                    (not isinstance(v,str) or not v.strip()) for v in final.values()):
                errors.append("final_requires_seven_rank_fields")
            if not parsed["envelope_valid"]:
                errors.append("invalid_think_answer_envelope")
            for rank in RANKS:
                if rank not in final or rank not in state["submitted"] or not self._same(
                        rank,state["values"][rank],final.get(rank),state["values"],override):
                    mismatches.append(rank)
                    endpoint["pending"]=list(set(endpoint["pending"])|{rank})
            if mismatches:
                errors.append("final_state_mismatch:"+",".join(mismatches))
            if state["pending"]:
                errors.append("unresolved_pending:"+",".join(state["pending"]))
            if tuple(e["rank"] for e in replay["ledger"] if e["kind"]=="taxon_detection"
                     and not e["redundant"])!=RANKS:
                errors.append("initial_detection_order_or_coverage")
        elif not replay["ledger"] and raw.strip():
            errors.append("no_parseable_events")
        chain=self._chain(replay["ledger"],state)
        if complete and self.require_final_review and not chain["valid"]:
            errors.append("missing_current_species_image_and_reverse_chain")
        phi_before,raw_correct=self._phi(state,cid,truth,mask,override)
        phi_final=self._phi(endpoint,cid,truth,mask,override)[0] if complete else 0.
        counts=Counter(replay["cost_counts"])
        counts["invalid"]=int(bool(errors))
        counts["incomplete"]=int(not complete)
        costs={k:counts[k]*self.costs[k] for k in self.costs}
        total_cost=sum(costs.values())
        # All prior event rewards are left untouched; failure/mismatch is settled
        # only at this final transition. The node balance is never paid twice.
        terminal_cost=costs["invalid"]+costs["incomplete"]
        settlement=dict(kind="terminal_settlement",phi_before=phi_before,phi_after=phi_final,
            node_reward=phi_final-phi_before,leaf_reward=float(leaf),hca_reward=float(hca),
            event_cost=terminal_cost,reward=float(leaf)+float(hca)+phi_final-phi_before-terminal_cost)
        sequence=[e["reward"] for e in replay["ledger"]]+[settlement["reward"]]
        total=float(leaf)+float(hca)+phi_final-total_cost
        _require(math.isclose(sum(sequence),total,rel_tol=0,abs_tol=1e-9),"Reward ledger failed to telescope")
        stats=dict(event_count=len(replay["ledger"]),
            detection_count=sum(e["kind"]=="taxon_detection" for e in replay["ledger"]),
            check_count=sum(e["kind"]=="taxon_check" for e in replay["ledger"]),
            revision_count=sum(e["kind"]=="taxon_revision" for e in replay["ledger"]),
            changed_revision_count=sum(e["genuine_revision"] for e in replay["ledger"]),
            redundant_action_count=counts["redundant"])
        trace=dict(valid=not errors,errors=errors,events=replay["ledger"],
                   final_path=final if complete else None,final_state=self._snapshot(state),action_stats=stats)
        return dict(total_reward=total,terminal_reward=total,task_reward=float(leaf)+float(hca),
            leaf_correct=leaf,hca_correct=hca,hca4_eligible=hca_eligible,
            hca4_correct=hca,core_ancestors_correct=all(final_correct[r] is True for r in CORE_RANKS[:-1]),
            phi_final=phi_final,phi_before_settlement=phi_before,weights=dict(self.weights),
            gamma=1.,known_rank_mask=mask,rank_mask=mask,rank_correct=final_correct,
            final_path=final if complete else None,parsed_final=final if complete else None,
            answer_complete=complete,seven_keys_valid=complete and set(final)==set(RANKS),
            ledger=replay["ledger"],node_ledger=replay["ledger"],terminal_settlement=settlement,
            reward_sequence=sequence,returns_to_go=reward_to_go(sequence),
            cost_counts={k:counts[k] for k in self.costs},costs=costs,action_cost=total_cost,trace=trace,
            trace_valid=not errors,protocol_flags=sorted(set(errors)),final_state=trace["final_state"],
            final_review=chain,revision=REVISION,scoring_revision="equivalent_species_content_v2",
            parser_revision=PARSER_REVISION,reward_scope="TRAIN_image_override" if override else "frozen_content_v2",
            image_override=copy.deepcopy(override),fix_or_tag_count_bonus=False,
            truncated_flag_does_not_erase_complete_answer=True)


def known_targets(scorer,class_id,image_id=None):
    return scorer.known_targets(class_id,image_id)


def terminal_score(raw,class_id,scorer,image_id=None,**kwargs):
    return scorer.score(raw,class_id,image_id,**kwargs)


def selection_plan(update,image_id,seed=42):
    return dict(rollout_index=stable_seed(seed,update,image_id,"pair_review_rollout")%4,
                macro_index=7+stable_seed(seed,update,image_id,"review_slot")%7,
                selected_before_sampling=True)


def select_review_site(raw,ids,tokenizer,planned_slot,scorer=None,cid=None,image_id=None):
    """Choose only the preplanned factual review macro; comparator is state-only.

    planned_slot can be an absolute macro index or a dict with macro_index and
    optional rank chosen before sampling. No rank is chosen from the next action.
    """
    plan=planned_slot if isinstance(planned_slot,dict) else {"macro_index":planned_slot}
    index=plan.get("macro_index")
    if type(index) is not int or index<0:
        raise ValueError("A preplanned absolute macro index is required")
    if scorer is not None:
        _require(cid is not None,"class ID required with scorer")
        events=scorer._events(raw)[0]
    else:
        events=actions.validate_completion(raw)["events"]
    if index>=len(events):
        return dict(eligible=False,reason="scheduled_macro_not_present")
    event=events[index]
    try:
        start=token_boundary(raw,ids,tokenizer,event["macro_start"])
        end=token_boundary(raw,ids,tokenizer,event["macro_end"])
        _require(start<end,"Empty factual macro")
        prefix=tokenizer.decode(ids[:start],skip_special_tokens=True,clean_up_tokenization_spaces=False)
        if scorer is not None:
            before=scorer.prefix_report(prefix,cid,image_id)
        else:
            before=actions.trace_from_prefix(prefix)
        if not before["valid"]:
            return dict(eligible=False,reason="invalid_pre_action_prefix",errors=before["errors"])
        state=before["state"]
        # Both this review action and its comparator require an actual prior.
        if event["kind"] not in ("taxon_check","taxon_revision") or event["rank"] not in state["submitted"]:
            return dict(eligible=False,reason="not_a_review_of_a_prior_commitment")
        rank=plan.get("rank")
        if rank is None:
            rank=next((r for r in reversed(RANKS) if r in state["submitted"]
                       and state["values"].get(r) is not None),None)
        if rank not in state["submitted"] or state["values"].get(rank) is None:
            return dict(eligible=False,reason="no_prior_for_preplanned_keep")
        comparator=actions.canonical_comparator(state,rank)
        if scorer is not None:
            trial=scorer.prefix_report(prefix+comparator["text"],cid,image_id)
        else:
            trial=actions.trace_from_prefix(prefix+comparator["text"])
        if not trial["valid"]:
            return dict(eligible=False,reason="comparator_not_a_legal_continuation")
        return dict(eligible=True,token_start=start,token_end=end,event=event,pre_state=state,
                    comparator=comparator,prefix_sha256=hashlib.sha256(prefix.encode()).hexdigest(),
                    prefix_report=before,prefix_ids=list(ids[:start]),actual_prefix_ids=list(ids[:end]),
                    action_cost_already_in_complete_branch_score=True)
    except (ValueError,KeyError) as exc:
        return dict(eligible=False,reason=str(exc))


def selected_macro(raw,ids,tokenizer,macro_index,scorer=None,class_id=None,image_id=None,**kwargs):
    return select_review_site(raw,ids,tokenizer,macro_index,scorer,class_id,image_id)
