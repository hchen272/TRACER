# Adapted from the original TRACER experiment source; see docs/method.md.
"""Identity-equivalent species resolution against a frozen lexicon.

Resolution uses a global frozen lexicon before examining the target class.
No model, network, thought mining, target-guided genus expansion or path repair.
"""
from __future__ import annotations

import re
from collections import defaultdict

_DASH = re.compile(r'[-\u2010\u2011\u2012\u2013\u2014\u2212]')
_UNKNOWN = {'unknown', 'uncertain', 'null', 'none', 'not identifiable', 'unspecified', 'sp', 'sp.', 'spp', 'spp.'}


def key(value):
    return ' '.join(_DASH.sub(' ', value).split()).casefold() if isinstance(value, str) and value.strip() else None




class Resolver:
    """Map complete name expressions to identities, without using ground truth."""
    def __init__(self, taxonomy, additions=None):
        self.lookup = defaultdict(set)
        self.evidence = defaultdict(list)
        self.identities = {}
        self.class_identities = {}
        def add(alias, identity, rule, sources=()):
            if key(alias):
                self.lookup[key(alias)].add(identity)
                self.evidence[key(alias)].append(dict(alias=alias, identity=identity, rule=rule, source_urls=list(sources)))
        for cl in taxonomy['classes']:
            ids = set()
            for ref in cl.get('reference_taxa', []):
                ident = key(ref.get('scientific_name'))
                if not ident:
                    continue
                self.identities[ident] = ref['scientific_name']
                ids.add(ident)
                add(ref['scientific_name'], ident, 'frozen_scientific_name', cl.get('source_urls', ()))
                add(ref.get('common_name'), ident, 'frozen_common_name', cl.get('source_urls', ()))
            self.class_identities[cl['class_id']] = ids
            for ident in ids:
                add(cl['class_name'], ident, 'frozen_CUB_common_name', cl.get('source_urls', ()))
        self.approved_additions = []
        for entry in (additions or {}).get('aliases', []):
            if entry.get('status') not in (None, 'verified', 'confirmed', 'accepted'):
                continue
            ident = key(entry.get('canonical_scientific_name'))
            if ident not in self.identities or not entry.get('source_urls'):
                raise ValueError('An added synonym requires a frozen canonical identity and primary source URL')
            for class_id in entry.get('class_ids', []):
                if ident not in self.class_identities[int(class_id)]:
                    raise ValueError('Synonym canonical identity is outside its declared CUB class scope')
            add(entry['alias'], ident, 'verified_taxonomic_synonym', entry['source_urls'])
            self.approved_additions.append(entry)

    def _atomic(self, text, genus, companion_genera=()):
        norm = key(text)
        if norm in self.lookup:
            ids = self.lookup[norm]
            return dict(status='resolved' if len(ids) == 1 else 'ambiguous_name',
                identities=sorted(ids), rule='complete_name_alias', observed=text,
                alias_evidence=self.evidence[norm])
        if norm is None or norm in _UNKNOWN or re.fullmatch(r'[A-Za-z]+\s+spp?\.', text.strip()):
            return dict(status='missing_or_unspecified', identities=[], rule=None, observed=text)
        abbreviation = re.fullmatch(r'([A-Za-z])\.\s*([A-Za-z][A-Za-z-]*)', text.strip())
        epithet = re.fullmatch(r'[A-Za-z][A-Za-z-]*', text.strip())
        if abbreviation or epithet:
            contexts = set(companion_genera)
            if isinstance(genus, str) and re.fullmatch(r'[A-Za-z][A-Za-z-]*', genus.strip()) and key(genus) not in _UNKNOWN:
                contexts.add(genus.strip())
            if abbreviation:
                contexts = {g for g in contexts if g[0].casefold() == abbreviation[1].casefold()}
                final_token = abbreviation[2]
                rule = 'abbreviation_expanded_with_predicted_genus'
            else:
                # An epithet alone is never resolved using the target or lexicon genus.
                contexts = {genus.strip()} if isinstance(genus, str) and genus.strip() in contexts else set()
                final_token = text.strip()
                rule = 'predicted_genus_plus_epithet'
            full_names = sorted({g+' '+final_token for g in contexts})
            resolved = {ident for name in full_names for ident in self.lookup.get(key(name), ())}
            # Competing emitted genus contexts must not be selected using target membership.
            if len({key(g) for g in contexts}) > 1:
                return dict(status='ambiguous_expansion', identities=sorted(resolved), rule=rule,
                            observed=text, expanded_names=full_names)
            if len(resolved) == 1:
                return dict(status='resolved', identities=sorted(resolved), rule=rule, observed=text,
                            expanded_names=full_names, alias_evidence=[e for name in full_names for e in self.evidence.get(key(name), ())])
            return dict(status='unresolved_frozen_lexicon' if not resolved else 'ambiguous_expansion',
                        identities=sorted(resolved), rule=rule, observed=text, expanded_names=full_names)
        return dict(status='unresolved_frozen_lexicon', identities=[], rule=None, observed=text)

    def resolve(self, species, predicted_genus=None):
        if not isinstance(species, str) or not species.strip():
            return dict(status='missing_or_nontext_species', identities=[], rule=None, observed=species)
        # Complete aliases take precedence over separators occurring inside real common names.
        direct = self._atomic(species, predicted_genus)
        if key(species) in self.lookup:
            return direct
        parenthetical = re.fullmatch(r'\s*([^()]+?)\s*\(([^()]+)\)\s*', species)
        parts = [parenthetical[1], parenthetical[2]] if parenthetical else re.split(r'\s*(?:/|;|,|\bor\b|\band\b)\s*', species, flags=re.I)
        if len(parts) == 1:
            return direct
        if any(not p.strip() for p in parts):
            return dict(status='unresolved_combination', identities=[], rule=None, observed=species)
        companions = set()
        for part in parts:
            # Only a complete scientific name actually emitted in the species field supplies context.
            norm = key(part)
            if norm in self.identities and re.fullmatch(r'[A-Za-z][A-Za-z-]+\s+[A-Za-z][A-Za-z-]+', part.strip()):
                companions.add(part.strip().split()[0])
        components = [self._atomic(p.strip(), predicted_genus, companions) for p in parts]
        identities = {ident for c in components for ident in c['identities']}
        if all(c['status'] == 'resolved' for c in components) and len(identities) == 1:
            return dict(status='resolved', identities=sorted(identities), rule='consistent_parallel_aliases',
                        observed=species, components=components)
        return dict(status='multiple_distinct_species' if len(identities) > 1 else 'unresolved_combination',
                    identities=sorted(identities), rule=None, observed=species, components=components)

