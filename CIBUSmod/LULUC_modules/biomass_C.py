from __future__ import annotations

import numpy as np
import pandas as pd

from ..utils.verbose_print import verbose_init
from ..utils.retriever import ParameterRetriever
from ..utils.data_attr import DataAttr
from ..utils.session_db import Session

#time-explicit tracking of areas with woody crops

#woody area, tracking the increase each year

class BiomassC:
    """
    Module that tracks carbon in living biomass of woody crops (e.g. orchards)
    using age cohorts, and provides yearly carbon inputs to soil for SoilC.

    Parameters
    ----------
    par : ParameterRetriever
    session : Session
    """

    agg_cols = ['region']
    lu = 'cropland'

    def __init__(
        self,
        par: ParameterRetriever,
        session: Session
    ) -> None:

        self.data_attr = DataAttr(self)
        self.par = par
        self.session = session

    def make_input(self) -> None:
        """Get yearly crop areas from the session for the crops covered."""
        # TODO: area per region x crop x prod_system, interpolate=True
        # TODO: select woody crops
        pass

    def run(self) -> None:
        """Track cohorts (planting, ageing, replanting, removal) for each scenario."""
        # TODO: initial age distribution (spin-up)
        # TODO: yearly loop: new planting from area increase, replanting at end of
        #       lifetime, removal of oldest cohorts when area falls
        pass

    def get_data(self):
        """Biomass C stocks per ha."""
        pass

    def get_flux(self):
        """Year-to-year change in biomass C stocks x area."""
        pass

    def get_soil_inputs(self):
        """Yearly C inputs to soil (litter, fine roots, prunings, residues at removal)."""
        pass
