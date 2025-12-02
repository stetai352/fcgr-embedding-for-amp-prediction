from typing import List
import numpy as np
from helpers.helpers import printv
from helpers.config_loader import ConfigLoader
import string
import h5py
import os
# --- Imports below this line are only used for sampling methods.
import random
import pulearn  # Package for Elkan's and Noto's posterior estimator
                # Also includes Bagging PU
from sklearn.svm import SVC

# Read config file via ConfigLoader Singleton
config_file_path = "sample_config.yaml" # TODO: Change back to "sample_config.yaml"
config = ConfigLoader()
config.load(config_file_path)  
config = config.get() 
  
class Sampler:
    # TODO: Diskutieren, ob das die korrekte Vorgehensweise zum Abspeichern ist.
    # (Weiteres Attribut zu jedem Eintrag hinzufügen, das die Konfidenz der PU-Methode speichert )
    
    def __init__(self):
        self.negative_samples = List[int]()
        self.positive_samples = List[int]()
        self.savepath = ""
  
    def sample(self, positive_data: List[int], unlabeled_data: List[int]):
        raise NotImplementedError("Sample method must be implemented by subclasses.")
    
    def store(self): # Speichern der Referenzen der gesampleten Daten in einer H5 Datei
        neg_samples = self.negative_samples
        pos_samples = self.positive_samples
        if self.savepath != "":
            path = self.savepath
        else:
            raise ValueError("Path for saving samples not specified. Try initializing sampling strategy first.")
        # ensure file exists
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with h5py.File(path, "a") as f:
            # ensure group exists
            grpn = f#.require_group("negatives") # Necessary if additional grouping is desired
            grpp = f
  
            # if dataset exists, delete it (in order to overwrite)
            if "neg_samples" in grpn:
                del grpn["neg_samples"]
            if "pos_samples" in grpp:
                del grpn["pos_samples"]
  
            # create new dataset
            dset = grpn.create_dataset(
                "neg_samples",
                data=neg_samples,      # writes immediately
                dtype="i"
            )
  
            dset = grpn.create_dataset("pos_samples",data=pos_samples,dtype="i")
  
# Beispielstrategien:
class DummySampler(Sampler):
    # For testing syntax
    # TODO: Remove
    
    def __init__(self):
        self.savepath = r"outputs\pu\samples\dummy_samples.h5"
  
    def sample(self, positive_data: List[int], unlabeled_data: List[int]): # -> List[int]: # No need for return statement when saving is done within sample() method
        self.negative_samples = [1,2,3]
        self.store()            
  
class RandomSampler(Sampler):
    def __init__(self):
        self.savepath = r"outputs\pu\samples\random_samples.h5"
  
    def sample(self, positive_data: List[int], unlabeled_data: List[int]):
        
        ratio_labeled=config["sampling"]["paramRandom"].get("ratio_labeled", 0.0)
        ratio_unlabeled=config["sampling"]["paramRandom"].get("ratio_unlabeled", 1.0)
        # defaulting to sampling the entire unlabeled dataset as negative data.

        self.positive_samples = positive_data
        self.negative_samples = []
        if ratio_labeled != 0.0:
            number_neg = ratio_labeled * len(positive_data)
            printv("Ratio of labeled was provided. Using this instead of ratio of unlabeled.", "info")
            if number_neg > len(unlabeled_data):
                self.negative_samples = unlabeled_data
                printv(f"Not enough unlabeled samples. Number of unlabeled is only {float(len(positive_data))/float(len(unlabeled_data)):.2f} of labeled. Defaulting to flagging all unlabeled data as negative.", "warning")
        else:
            if ratio_unlabeled > 1.0:
                ratio_unlabeled = 1.0
                printv(f"Parameter ratio_unlabeled must not be > 1. Defaulting to 1.", "warning")
            number_neg = ratio_unlabeled * len(unlabeled_data)

        n = random.choices(unlabeled_data, k=number_neg)
        self.negative_samples = np.column_stack(n, [1]* len(n))
        
        self.store()
  
class SequentialSampler(Sampler):
    def sample(self, data: List[int]) -> List[int]:
        pass
  
class PU_Spy_Sampler(Sampler):
    def sample(self, data: List[int]) -> List[int]:
        pass

class Class_Posterior(Sampler):
    # Posterior estimation/Class posterior by Elkan and Noto
    
    def __init__(self):
        self.savepath = r"outputs\pu\samples\class_posterior_samples.h5"

    def sample(self, positive_data: List[int], unlabeled_data: List[int]):
        # wrapper for pulearn's Elkanoto classifier
        
        # initialize
        labeled = len(positive_data)
        unlabeled = len(unlabeled_data)
        X = positive_data + unlabeled_data
        y = ([1] * labeled) + ([-1] * unlabeled)

        # read parameters for SVC and Classifier
        # Read pulearn documentation for details
        # TODO: reference documentation in config
        C = config["sampling"]["paramClassPosterior"].get("C", 10)
        kernel = config["sampling"]["paramClassPosterior"].get("kernel", 'rbf')
        gamma = config["sampling"]["paramClassPosterior"].get("gamma", 0.4)
        probability = config["sampling"]["paramClassPosterior"].get("probability", True)
        hold_out_ratio = config["sampling"]["paramClassPosterior"].get("hold_out_ratio", 0.2)

        # generate fit
        svc = SVC(C=C, kernel=kernel, gamma=gamma, probability=probability) 
        pu_estimator = pulearn.WeightedElkanotoPuClassifier(
            estimator=svc, labeled=labeled, unlabeled=unlabeled, hold_out_ratio=hold_out_ratio)
        p = pu_estimator.fit(X, y).predict_proba(unlabeled_data)

        xp = np.column_stack((unlabeled_data, p))

        # TODO: choose different thresholds? don't force decision around the border
        self.negative_samples = filter(lambda t: t[1] <  0.5, xp) 
        self.positive_samples = filter(lambda t: t[1] >= 0.5, xp)
        self.store


# Strategien-Registry (Mapping)
SAMPLING_STRATEGIES = {
    "dummy": DummySampler, # TODO: Remove
    "random": RandomSampler,
    "sequential": SequentialSampler,
    "puSpy": PU_Spy_Sampler,
    "class_posterior": Class_Posterior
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