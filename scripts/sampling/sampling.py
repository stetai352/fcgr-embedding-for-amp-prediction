
from typing import List
from helpers.helpers import printv
import string
import h5py
import os

class Sampler:
    def __init__(self):
        self.samples = []
        self.savepath = ""

    def sample(self, data: List[int]):
        raise NotImplementedError("Sample method must be implemented by subclasses.")
    
    def store(self): # Speichern der Referenzen der gesampleten Daten in einer H5 Datei
        samples = self.samples
        if self.savepath != "":
            path = self.savepath
        else:
            raise ValueError("Path for saving samples not specified. Try initializing sampling strategy first.")
        # ensure file exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with h5py.File(path, "a") as f:
            # ensure group exists
            grp = f.require_group("negatives")

            # if dataset exists, delete it (in order to overwrite)
            if "samples" in grp:
                del grp["samples"]

            # create new dataset
            dset = grp.create_dataset(
                "samples",
                data=samples,      # writes immediately
                dtype="i"
            )

# Beispielstrategien:
class DummySampler(Sampler):
    # For testing syntax
    # TODO: Remove
    def __init__(self):
        self.savepath = r"outputs\pu\samples\dummy_samples.h5"

    def sample(self, data: List[int]): # -> List[int]: # No need for return statement when saving is done within sample() method
        self.samples = [1,2,3]
        self.store()

    """
    def store(self):
        samples = self.samples
        path = r"outputs\pu\dummy_samples.h5"
        # ensure file exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with h5py.File(path, "a") as f:
            # ensure group exists
            grp = f.require_group("negatives")

            # if dataset exists, delete it (in order to overwrite)
            if "samples" in grp:
                del grp["samples"]

            # create new dataset
            dset = grp.create_dataset(
                "samples",
                data=samples,      # writes immediately
                dtype="i"
            )
    """
            

class RandomSampler(Sampler):
    def sample(self, data: List[int]) -> List[int]:
        pass

class SequentialSampler(Sampler):
    def sample(self, data: List[int]) -> List[int]:
        pass

class PU_Spy_Sampler(Sampler):

    def sample(self, data: List[int]) -> List[int]:
        pass
    
# Strategien-Registry (Mapping)
SAMPLING_STRATEGIES = {
    "dummy": DummySampler, # TODO: Remove
    "random": RandomSampler,
    "sequential": SequentialSampler,
    "puSpy": PU_Spy_Sampler
}

def get_samplers(strategy_names: str):
    printv("Angeforderte Sampling Strategien: "+strategy_names)
    if(strategy_names== "all"): # Andwenden aller Strategien, falls gefordert
        #printv(SAMPLING_STRATEGIES.items())
        return SAMPLING_STRATEGIES.items()
    #Gibt eine Sampler-Instanz zurück, wenn die Strategie gültig ist
    strategy_names = strategy_names.translate({ord(c): None for c in string.whitespace}).lower().split(",")
    strategies = []
    for strategy_name in strategy_names:
   
        if strategy_name not in SAMPLING_STRATEGIES:
            raise ValueError(f"Unbekannte Sampling-Strategie: {strategy_name}")
        
        printv(f"Sampling Strategie: {strategy_name}")
        strategies.append((strategy_name, SAMPLING_STRATEGIES[strategy_name]))
    return strategies  # Instanz erzeugen