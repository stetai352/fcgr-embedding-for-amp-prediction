
from typing import List
from helpers.helpers import printv

# Beispielstrategien:
class RandomSampler:
    def sample(self, data: List[int]) -> List[int]:
        pass

class SequentialSampler:
    def sample(self, data: List[int]) -> List[int]:
        pass


# Strategien-Registry (Mapping)
SAMPLING_STRATEGIES = {
    "random": RandomSampler,
    "sequential": SequentialSampler,
}

def get_sampler(strategy_name: str):
    #Gibt eine Sampler-Instanz zurück, wenn die Strategie gültig ist
    strategy_name = strategy_name.lower()
    printv("Angeforderte Sampling Strategie: "+strategy_name)
    if(strategy_name == "all"): # Andwenden aller Strategien, falls gefordert
        printv(SAMPLING_STRATEGIES.items())
        return SAMPLING_STRATEGIES.items()
    elif strategy_name not in SAMPLING_STRATEGIES:
        raise ValueError(f"Unbekannte Sampling-Strategie: {strategy_name}")
    
    printv(f"Sampling Strategie: {strategy_name}")
    return SAMPLING_STRATEGIES[strategy_name]()  # Instanz erzeugen