import os
import logging
import sys
import uproot
import numpy as np
import awkward as ak

from matplotlib import pyplot as plt


nuisance_flat_tree_vars = [ 'Mode',
                            'GENIEResCode',
                            'cc',
                            'PDGnu',
                            'Enu_true',
                            'tgt',
                            'tgta',
                            'tgtz',
                            'PDGLep',
                            'ELep',
                            'CosLep',
                            'Q2',
                            'q0',
                            'q3',
                            'Enu_QE',
                            'Q2_QE',
                            'W_nuc_rest',
                            'W',
                            'W_genie',
                            'x',
                            'y',
                            'Erecoil_minerva',
                            'Erecoil_charged',
                            'EavAlt',
                            'Emiss',
                            'pmiss',
                            'Emiss_preFSI',
                            'pmiss_preFSI',
                            'CosThetaAdler',
                            'PhiAdler',
                            'dalphat',
                            'dpt',
                            'dphit',
                            'pnreco_C',
                            'nfsp',
                            'px',
                            'py',
                            'pz',
                            'E',
                            'pdg',
                            'pdg_rank',
                            'ninitp',
                            'px_init',
                            'py_init',
                            'pz_init',
                            'E_init',
                            'pdg_init',
                            'nvertp',
                            'px_vert',
                            'py_vert',
                            'pz_vert',
                            'E_vert',
                            'pdg_vert',
                            'Weight',
                            'InputWeight',
                            'RWWeight',
                            'fScaleFactor',
                            'CustomWeight',
                            'CustomWeightArray',
                            'flagCCINC',
                            'flagNCINC',
                            'flagCCQE',
                            'flagCC0pi',
                            'flagCCQELike',
                            'flagNCEL',
                            'flagNC0pi',
                            'flagCCcoh',
                            'flagNCcoh',
                            'flagCC1pip',
                            'flagNC1pip',
                            'flagCC1pim',
                            'flagNC1pim',
                            'flagCC1pi0',
                            'flagNC1pi0',
                            'flagCC0piMINERvA',
                            'flagCC0Pi_T2K_AnaI',
                            'flagCC0Pi_T2K_AnaII']

nu_fine_binning = [0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7, 
                   0.75, 0.8, 0.85, 0.9, 0.95, 1, 1.05, 1.1, 1.15, 1.2, 1.25, 1.3, 1.35, 1.4, 1.45, 
                   1.5, 1.55, 1.6, 1.65, 1.7, 1.75, 1.8, 1.85, 1.9, 1.95, 2, 2.05, 2.1, 2.15, 2.2, 
                   2.25, 2.3, 2.35, 2.4, 2.45, 2.5, 2.55, 2.6, 2.65, 2.7, 2.75, 2.8, 2.85, 2.9, 2.95, 
                   3, 3.05, 3.1, 3.15, 3.2, 3.25, 3.3, 3.35, 3.4, 3.45, 3.5, 3.55, 3.6, 3.65, 3.7, 
                   3.75, 3.8, 3.85, 3.9, 3.95, 4, 4.05, 4.1, 4.15, 4.2, 4.25, 4.3, 4.35, 4.4, 4.45, 
                   4.5, 4.55, 4.6, 4.65, 4.7, 4.75, 4.8, 4.85, 4.9, 4.95, 5, 5.05, 5.1, 5.15, 5.2, 
                   5.25, 5.3, 5.35, 5.4, 5.45, 5.5, 5.55, 5.6, 5.65, 5.7, 5.75, 5.8, 5.85, 5.9, 5.95, 
                   6, 6.05, 6.1, 6.15, 6.2, 6.25, 6.3, 6.35, 6.4, 6.45, 6.5, 6.55, 6.6, 6.65, 6.7, 
                   6.75, 6.8, 6.85, 6.9, 6.95, 7, 7.05, 7.1, 7.15, 7.2, 7.25, 7.3, 7.35, 7.4, 7.45, 
                   7.5, 7.55, 7.6, 7.65, 7.7, 7.75, 7.8, 7.85, 7.9, 7.95, 8, 8.05, 8.1, 8.15, 8.2, 
                   8.25, 8.3, 8.35, 8.4, 8.45, 8.5, 8.55, 8.6, 8.65, 8.7, 8.75, 8.8, 8.85, 8.9, 8.95, 
                   9, 9.05, 9.1, 9.15, 9.2, 9.25, 9.3, 9.35, 9.4, 9.45, 9.5, 9.55, 9.6, 9.65, 9.7, 
                   9.75, 9.8, 9.85, 9.9, 9.95, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 
                   23, 24, 25, 26, 27, 28, 29, 30]

class GenericVector():
    """A class object for loading GenericVectors produced in Nuisance. See nuisance tutorials on how to generate these"""

    def __init__(self, inputfile):
        self.input_file = inputfile
        self.data = self._load_data()
        #self.calculate_true_dpt()

    def calculate_true_dpt(self):
        """Create new column called 'true_dpt' which calculates transverse kinematic imbalance for outgoing nucleon and lepton"""
        """TODO: Need to write more that true_dpt. generalize data.iterrows() to add dpt and visible energy LKI"""
    
        px = ak.Array(self.data["px"].to_list())  # convert to a uniform awkward array
        py = ak.Array(self.data["py"].to_list())
        self.data['true_dpt'] =  ak.where(
                                ((ak.num(px) >= 2) & (ak.num(py) >=2)),
                                np.sqrt((px[:, 0] + px[:, 1])**2 + (py[:, 0] + py[:, 1])**2),
                                -9999.0
                            )

    def draw(self, var, ax, bins=None):
        """ Draw histogram of variable. Return bins (in case overlaying with another variable of another source)"""
        stats = self.data[var].describe()
        min, max = stats['min'], stats['max']
        b = []
        if bins: 
            b = bins
        if min and max:
            if max - min <= 1:
                b = np.linspace(int(min)-1, int(max)+1, 3)
            else:
                b = np.linspace(int(min)-1, int(max)+1, 100)
        
        hist_n, histbins, histpatches =  ax.hist(self.data[var], bins=b, histtype='step')
        return (hist_n, histbins, histpatches)

    def get_input_file(self):
        """Getter for returning the input file associated with this GenericVector"""
        return self.input_file
    
    def get_file_handle(self):
        """Getter method for getting a file handle name (possibly used as name for plot describing where sample came from)"""
        return os.path.basename(self.input_file).rstrip(".root")
    
    def get_data(self):
        """Getter method for getting pandas dataframe"""
        return self.data
    
    def _load_data(self):
        """Internal method for loading data into a pandas dataframe from uproot"""
        with uproot.open(self.input_file)["FlatTree_VARS"] as f:
            df = f.arrays(library='pd')
        return df

    def get_mode_summary_stats(self):
        """Get Mode Summary Statistics from self.data['Mode']"""
        """Returns a pd.Series of unique values in self.data['Mode']"""
        return self.data['Mode'].value_counts()

    def get_ana_summary_stats(self):
        """Get Ana Summary Statistics from self.data['flagCC0Pi_T2K_AnaI', 'flagCC0Pi_T2K_AnaII','flagCC0piMINERvA']"""
        return {'flagCC0Pi_T2K_AnaI': self.data['flagCC0Pi_T2K_AnaI'].value_counts(),
                'flagCC0Pi_T2K_AnaII': self.data['flagCC0Pi_T2K_AnaII'].value_counts(),
                'flagCC0piMINERvA': self.data['flagCC0piMINERvA'].value_counts()}
    
    def plot_mode_summary_stats(self, ax, fig, bins=None):
        """Histogram modes in self.data. It takes as arguments a matplotlib ax, fig and plots data on those objects. 
        Unless bins are specified, it generates some standard binning expected for task. """
        if not bins: 
            bins = np.linspace(-52.5, 52.5, 106)
        
        xmin, xmax = self.data['Mode'].min(), self.data['Mode'].max()
        ax.hist(self.data['Mode'], bins=bins)
        ax.set_xlim(xmin-1, xmax+1)
        return 0
    
    def plot_true_neutrino_energy(self, ax, fig, bins=None, label=None):
        """Histogram the neutrino energy for this file"""
        if not bins:
            bins = nu_fine_binning
        ax.hist(self.data['Enu_true'], bins=bins, histtype='step', label=label, weights=self.data['fScaleFactor'])
        return 0
    
