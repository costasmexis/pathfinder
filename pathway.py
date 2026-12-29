# Add path to the model
import sys
sys.path.append("../")
from microorganism import Microorganism
from data import Data
import pandas as pd
import numpy as np
import requests
import re

class Pathway:
    def __init__(self):
        self.source = None
        self.target = None
        self.graph = None
        
        self.weight = 'mol_weight'
        
        self.pred_paths = None
        self.idx_smi = None   # ranking of pred_paths, best first

        # Store signle paths (compound form, reaction form)
        self.path_compound = None
        self.path_reactions = None
        # Store the selected pathway reactions after the def select_reactions()
        self.selected_pathway_reactions = None
        # Store directions of each selected reaction
        self.direction = None
        # Store metabolites available in the host microorganism
        self.cobra_kegg_mets = None

    def initialize(self, source, target, graph):
        self.source = source
        self.target = target
        self.graph = graph

    def get_pathway(self, rerank='smiles'):
        self.pred_paths, self.idx_smi = self.graph.constrained_shortest_path(
            self.source, self.target, weight=self.weight, rerank=rerank)

    def print_pathway(self, with_reactions=False, to_bigg=False):
        print(f'Pathway from {self.source} to {self.target}:')
        for j in range(len(self.idx_smi)):
            path = self.pred_paths[self.idx_smi[j]]
            print(path)

            if with_reactions:
                reactions = self.get_pathway_reactions(path)
                print(reactions)

            if to_bigg:
                bigg_pathway = self.kegg_to_bigg_pathway(path)
                print(bigg_pathway)

                if with_reactions:
                    bigg_reactions = []
                    for rxn_list in reactions:
                        bigg_reactions.append([self.kegg_to_bigg_reaction(rxn) for rxn in rxn_list])
                    print(bigg_reactions)

                print('\n')

    def kegg_to_bigg_pathway(self, kegg_pathway: list) -> list:
        bigg_pathway = [self.kegg_to_bigg_compound(cpd) for cpd in kegg_pathway]
        return bigg_pathway
    
    ''' Update self.cobra_kegg_mets with metabolites available in the host microorganism '''
    def _update_cobra_kegg_mets(self, cobra_model: Microorganism) -> list:
        self.cobra_kegg_mets = [k for ks in cobra_model.metabolites_df['kegg_all'] for k in ks]

    ''' Function to define self.path_compound and self.path_reactions given a single pathway '''
    def single_pathway(self, path: list):
        self.path_compound = path
        self.path_reactions = self.get_pathway_reactions(path)
        self.selected_pathway_reactions = []
        self.direction = []
        return self.path_compound, self.path_reactions

    ''' list of arrays to list of lists '''
    def _list_of_arrays_to_list_of_lists(self, l: list) -> list:
        return [list(x) for x in l]

    ''' get reactions between pathway compounds '''
    def get_pathway_reactions(self, path: list, to_bigg=False) -> list:
        reactions = []
        for i in range(len(path)-1):
            cpd_a = path[i]
            cpd_b = path[i+1]
            reactions.append(self.graph.get_reaction_by_compounds(cpd_a, cpd_b))

        reactions = self._list_of_arrays_to_list_of_lists(reactions)
        return reactions            

    ''' KEGG compound to BIGG compound '''
    def kegg_to_bigg_compound(self, kegg_id: str) -> str:
        response = requests.post(
            'http://bigg.ucsd.edu/advanced_search_external_id_results',
            data={'database_source': 'kegg.compound', 'query':kegg_id}
        )

        try:
            return re.search(r'/models/universal/metabolites/([^"]+)', response.text).group(1)
        except AttributeError:
            return 'Not found'

    ''' KEGG reaction to BIGG reaction '''
    def kegg_to_bigg_reaction(self, kegg_id: str) -> str:
        response = requests.post(
            'http://bigg.ucsd.edu/advanced_search_external_id_results',
            data={'database_source': 'kegg.reaction', 'query':kegg_id}
        )

        try:
            return re.search(r'/models/universal/reactions/([^"]+)', response.text).group(1)
        except AttributeError:
            return 'Not found'

    @staticmethod
    def _orient(reaction, compound):
        """Split a KEGG reaction into (reactants, products, arrow) so that `compound`
        (the pathway metabolite entering the step) is on the reactant side.
        arrow is '-->' if that is the written direction, '<--' if it is reversed."""
        left, right = reaction.compounds[0], reaction.compounds[1]
        if compound in left:
            return left, right, '-->'
        if compound in right:
            return right, left, '<--'
        return None, None, None

    ''' Select one reaction per pathway step. Candidates are tried in table order; the first whose reactants are
        all available (host metabolites or products of earlier selected steps) is kept, together with its direction
        along the pathway flow. prefer_host=True tries reactions that the host model already carries first. That is
        off by default: for crotonoyl-CoA -> butanoyl-CoA it would pick the host's FAD-dependent acyl-CoA
        dehydrogenase run in reverse instead of the NADH-dependent trans-enoyl-CoA reductase that the validated
        route needs. An edge can be realised by several reactions with different energetics (acetyl-CoA ->
        malonyl-CoA: a carboxylation without ATP, or acetyl-CoA carboxylase); 22_design_thermo.py evaluates them. '''
    def select_reactions(self, data: Data, cobra_model: Microorganism, verbose=False, prefer_host=False) -> None:
        self.selected_pathway_reactions = []
        self.direction = []
        self._update_cobra_kegg_mets(cobra_model)
        available = set(self.cobra_kegg_mets)
        host_rxns = cobra_model.kegg_reactions if prefer_host else set()

        for j, candidates in enumerate(self.path_reactions):
            chosen = None
            for r_i in sorted(candidates, key=lambda r: r not in host_rxns):
                reactants, products, arrow = self._orient(data.reactions[r_i], self.path_compound[j])
                if reactants is None:
                    continue
                if verbose:
                    print(f'Step {j}: {r_i} {data.reactions[r_i].equation} reactants={reactants}')
                if all(c in available for c in reactants):
                    chosen = (r_i, products, arrow)
                    break
            if chosen is None:
                raise ValueError(f'No feasible reaction for step {j} '
                                 f'({self.path_compound[j]} -> {self.path_compound[j+1]})')
            r_i, products, arrow = chosen
            self.selected_pathway_reactions.append(r_i)
            self.direction.append(arrow)
            available.update(products)

    def find_feasible_pathway(self, data: Data, cobra_model: Microorganism, verbose=False) -> int:
        """Walk the ranked candidate paths and keep the first one whose every step can be
        realised in the host (see select_reactions). Returns its position in the ranking,
        or raises ValueError if none of the candidates is feasible."""
        for pos, idx in enumerate(self.idx_smi):
            self.single_pathway(self.pred_paths[idx])
            try:
                self.select_reactions(data, cobra_model, verbose=verbose)
                return pos
            except ValueError:
                continue
        raise ValueError(f'No host-feasible pathway among {len(self.pred_paths)} candidates')

    def _str_map(self, string, df: pd.DataFrame, arrow: str, col = 'metabolites') -> str:
        # Replace <=> with the chosen arrow in string
        string = string.replace('<=>', arrow)
        for i in range(len(df)):
            string = string.replace(df.iloc[i]['kegg'], df.iloc[i][col])
        return string

    ''' Save reactions to add to GEM to file '''
    def _reactions_to_file(self, EQS: list, filename: str) -> None:
        df = pd.DataFrame()
        df['Reaction'] = ['R' + str(i) for i in range(1, len(EQS)+1)]
        df['Equation'] = EQS
        df.to_csv(filename, index=False)

    ''' Equations to add to the GEM, oriented along the pathway flow '''
    def reactions_add_gem(self, data: Data, cobra_model: Microorganism, col = 'metabolites', save=False) -> list:
        # map KEGG ids only to cytosolic metabolites that actually have a KEGG annotation
        mets = cobra_model.metabolites_df
        mets = mets[(mets['compartment'] == 'c') & (mets['kegg'] != 'NA')].drop_duplicates('kegg')
        EQS = []
        for rxn, arrow in zip(self.selected_pathway_reactions, self.direction):
            equation = self._str_map(data.reactions[rxn].equation, mets, arrow, col)
            EQS.append(equation)
        if save:
            filename = f'../results/{self.source}_{self.target}_{col}_reactions.csv'
            self._reactions_to_file(EQS, filename)
        return EQS

    def __str__(self):
        return f'Pathway from {self.source} to {self.target}'
