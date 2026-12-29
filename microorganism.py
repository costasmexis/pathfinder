import pandas as pd
import numpy as np
from tqdm import tqdm
from data import Data
from compound import Compound
from reaction import Reaction
import cobra

class Microorganism:
    def __init__(self, cobra_model):
        self.cobra_model = cobra_model
        self.metabolites_names = [m.name for m in self.cobra_model.metabolites]
        self.metabolites_id = [m.id for m in self.cobra_model.metabolites]
        self.reactions_names = [r.name for r in self.cobra_model.reactions]
        self.reactions_id = [r.id for r in self.cobra_model.reactions]
        self.name = self.cobra_model._id
        self.metabolites_df = None
        self.reactions_df = None

        self._create_metabolites_df()
        self._create_reactions_df()

    def _create_metabolites_df(self):
        metabolites_kegg = []
        metabolites_kegg_all = []     # a model metabolite can carry several KEGG ids (e.g. hco3: C01353, C00288)
        metabolites_seed = []
        compartments = []
        for m in self.metabolites_id:
            try:
                kegg_id = self.cobra_model.metabolites.get_by_id(m)._annotation['kegg.compound']
                kegg_id = [kegg_id] if isinstance(kegg_id, str) else list(kegg_id)
                metabolites_kegg.append(kegg_id[0])
                metabolites_kegg_all.append(kegg_id)
            except KeyError:
                kegg_id = "NA"
                metabolites_kegg.append(kegg_id)
                metabolites_kegg_all.append([])
            try:
                seed_id = self.cobra_model.metabolites.get_by_id(m)._annotation['seed.compound']
                metabolites_seed.append(seed_id[0])
            except KeyError:
                seed_id = "NA"
                metabolites_seed.append(seed_id)  
            comp = self.cobra_model.metabolites.get_by_id(m).compartment
            compartments.append(comp)

        # Create dataframe with metabolites and their KEGG ID
        self.metabolites_df = pd.DataFrame({"metabolites": self.metabolites_id, 
                                            "kegg": metabolites_kegg, 
                                            "kegg_all": metabolites_kegg_all,
                                            "seed": metabolites_seed,
                                            "compartment": compartments})

    def _create_reactions_df(self):
        reactions_kegg = []
        reactions_kegg_all = []
        for r in self.reactions_id:
            try:
                kegg_id = self.cobra_model.reactions.get_by_id(r)._annotation['kegg.reaction']
                kegg_id = [kegg_id] if isinstance(kegg_id, str) else list(kegg_id)
                reactions_kegg.append(kegg_id[0])
                reactions_kegg_all.append(kegg_id)
            except KeyError:
                reactions_kegg.append('NA')
                reactions_kegg_all.append([])

        self.reactions_df = pd.DataFrame({"reactions": self.reactions_id, "kegg": reactions_kegg,
                                          "kegg_all": reactions_kegg_all})
        # KEGG reactions the host model already carries (used to prefer native over heterologous steps)
        self.kegg_reactions = {k for ks in reactions_kegg_all for k in ks}


    def __str__(self) -> str:
        return f"{self.cobra_model._id} ({len(self.metabolites_id)} metabolites, {len(self.reactions_id)} reactions)"
    
    