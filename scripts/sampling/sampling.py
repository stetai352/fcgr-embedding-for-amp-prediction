
from typing import List
from helpers.helpers import printv
import string

class Sampler:
    def sample(self, data: List[int]) -> List[int]:
        raise NotImplementedError("Sample method must be implemented by subclasses.")
    
    def store(): # Speichern der Referenzen der gesampleten Daten in einer H5 Datei
        pass

# Beispielstrategien:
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