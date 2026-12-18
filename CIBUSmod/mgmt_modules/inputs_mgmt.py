import getpass
import logging
import os
import sys
import warnings
from contextlib import ExitStack
from importlib.metadata import version as package_version

import pandas as pd
from packaging.version import Version
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING

from ..utils.verbose_print import verbose_init
from ..utils.misc import index_to_multi

from ecoinvent_interface import Settings, EcoinventProcess, ProcessFileType
import xml.dom.minidom as minidom
from pathlib import Path

if TYPE_CHECKING:
    from ..main_modules.demand_and_conversions import DemandAndConversions
    from ..main_modules.crop_prod import CropProduction
    from ..main_modules.waste_and_circularity import WasteAndCircularity
    from ..utils.retriever import ParameterRetriever

class InputsMgmt(object):
    '''
    Management module that handles the calculation of emissions in the supply
    chain of inputs. Emissions are either manually specified or retrieved from
    Ecoinvent.

    Parameters
    ----------
    demand : DemandAndConversions object
    crops : CropProduction object
    herds : (pandas.Series of) AnimalHerd object(s)
    par : ParameterRetriever object
    ecoinvent_settings : dict
        Dict with <setting name> : <value>
        Allowed settings are:
            'version' : str, default '3.7.1'
            'system_model' : str, default 'cutoff'
    ecoinvent_compounds_dict : dict
        Dict with <ecoinvent compound name> : <compound name>
        Used to translate the names of the elementary flows
        in Ecoinvent to the names used in CIBUSmod.
        Only compounds specified as keys in this dict will
        be retrieved from Ecoinvent.

    '''

    def __init__(
        self,
        demand: "DemandAndConversions",
        crops: "CropProduction",
        waste: "WasteAndCircularity",
        herds: pd.Series,
        par: "ParameterRetriever",
        ecoinvent_settings: dict = {
            'version' : '3.7.1',
            'system_model' : 'cutoff'
        },
        # This dict is used to translate ecoinvent elementary flow names to
        # compound names used in CIBUSmod. Only elementary flows in this
        # dict will be used.
        ecoinvent_compounds_dict: dict = {
            'Carbon dioxide, fossil' : 'CO2',
            'Methane, non-fossil' : 'CH4bio',
            'Methane, fossil' : 'CH4fos',

            'Carbon monoxide, fossil' : 'CO',
            'Carbon monoxide, non-fossil' : 'CO',
            'Carbon monoxide, from soil or biomass stock' : 'CO',

            'Dinitrogen monoxide' : 'N2O',
            'Ammonia' : 'NH3',
            'Ammonium' : 'NO3',
            'Ammonium, ion' : 'NO3',
            'Nitrogen oxides' : 'NOx',

            'Phosphate' : 'PO4',

            'Sulfur dioxide' : 'SO2',

            'NMVOC, non-methane volatile organic compounds' : 'NMVOC',

            'Particulate Matter, > 10 um' : 'PM',
            'Particulate Matter, < 2.5 um' : 'PM',
            'Particulate Matter, > 2.5 um and < 10um' : 'PM',
        }
    ):

        self.par = par
        self.demand = demand
        self.crops = crops
        self.waste = waste

        self.ei_compounds = ecoinvent_compounds_dict

        if isinstance(herds, pd.Series):
            self.herds = herds
        else:
            self.herds = pd.Series(
                data=herds,
                index=pd.MultiIndex.from_tuples(
                    [(herds.species,herds.breed,herds.prod_system,herds.sub_system)],
                    names=['species','breed','prod_system','sub_system']
                )
            )

        path = os.path.join(self.par.data_path,'ecoinvent')
        self.get_ecoinvent_data(ecoinvent_settings, path)

        self.get_data()

    def get_ecoinvent_data(self, ecoinvent_settings, path):

        ei_version = ecoinvent_settings['version']
        ei_model = ecoinvent_settings['system_model']
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        # Get inputs and ecoinvent activity ids
        inputs_and_ei_ids = self.par.get_unique(['input','ecoinvent_id'])

        # Get ecoinvent data files needed
        files_needed = [
            path / f'ecoinvent-{ei_version}-{ei_model}-lci-{ei_id}.xml'
            for ei_id in inputs_and_ei_ids.ecoinvent_id
        ]
        missing = {
            ei_id: file
            for ei_id, file in zip(inputs_and_ei_ids.ecoinvent_id, files_needed)
            if not file.is_file()
        }
        if missing:
            _ei_get_files(ei_version, ei_model, path, missing)

        d=[]
        for inpt, ei_activity_id, file in zip(inputs_and_ei_ids.input,inputs_and_ei_ids.ecoinvent_id,files_needed):
            # Read activity data from ecoinvent xml files
            activity_name, geography_name, reference_unit, ee = \
                _read_xml(file)

            # Create dataframe and sum flows of the same compound and compartment
            df = (
                pd.DataFrame(ee)
                .groupby(['ecoinvent_compartment','compound','ecoinvent_unit'])
                .sum()
                .T
                .set_index(pd.MultiIndex.from_tuples(
                    [(inpt,ei_activity_id,geography_name,activity_name,reference_unit)],
                    names = ['input','ecoinvent_id','ecoinvent_geography','ecoinvent_activity','ecoinvent_reference_unit']
                ))
            )

            d.append(df)

        # concatenate dataframe
        df = pd.concat(d)
        # Scale from ecoinvent unit to 'input' unit (according to parameter Excel sheet)
        df = df * self.par.get_from_frame('input_to_ecoinvent',df)

        # Store full ecoinvent LCI data with metadata
        self.ecoinvent_data = df

    def get_data(self):

        # Simplify ecoinvent data to use in calculations
        data = (
            self.ecoinvent_data
            # Select only compounds used and rename. HANDLE ALL COMPOUNDS IN FUTURE!
            .loc[:,self.ecoinvent_data.columns.get_level_values('compound').isin(self.ei_compounds)]
            .rename(self.ei_compounds, axis=1)
            # Drop all index levels except 'input'
            .droplevel(self.ecoinvent_data.index.names[1:])
            # Group and sum by compound. All compartments are aggregated.
            # Do we need to handle different compartments?
            .T.groupby('compound').sum().T
            .stack()
        )

        # Get user-defined emissions
        self.par.clear()
        user_data = pd.Series(index=self.par.get_unique(['input', 'compound'], 'parameter == "emission"').set_index(['input', 'compound']).index)
        user_data.loc[:] = self.par.get('emission', **user_data.index.to_frame().to_dict('list'))

        # Reindex data to union of data and user_data
        data = data.reindex(data.index.union(user_data.index))

        # Update data based on user-defined emissions
        # Note: any user defined emissions of a compound for an input will replace
        # emissions of that compound according to ecoinvent
        data.update(user_data)

        self.data = data


    def calculate(self, verbose=False):

        # Define functions to print progress messages if verbose==True
        vprint = verbose_init(verbose, id_str='InputsMgmt')
        vprint('Calculating supply chain emissions for food processing inputs (NOT IMPLEMENTED) ...')

        vprint('Calculating supply chain emissions for crop production inputs  ...')
        self.calculate_emissions(
            module = self.crops,
            attr = 'energy_use',
            inputs_in_col = 'energy_source'
        )
        for attr in ['mineral_N','mineral_P','mineral_K','liming']:
            self.calculate_emissions(
                module = self.crops,
                attr = f'fertiliser.{attr}',
                inputs_in_col = 'fertiliser_type'
            )

        vprint('Calculating supply chain emissions for waste management and circularity inputs ...')
        self.calculate_emissions(
            module = self.waste,
            attr = 'energy_use',
            inputs_in_col = 'energy_source'
        )
        try:
            self.calculate_emissions(
                module = self.waste,
                attr = 'wastewater.energy_use',
                inputs_in_col = 'energy_source'
            )
            self.calculate_emissions(
                module = self.waste,
                attr = 'wastewater.input_use',
                inputs_in_col = 'input'
            )
        except KeyError:
            # If wastewater data attributes not present
            # silently continue as these are not created
            # if wastewater treatment was not parametrized
            # in dataset.
            pass

        vprint('Calculating supply chain emissions for animal herd inputs ...')
        for h in self.herds:
            self.calculate_emissions(
                module = h,
                attr = 'energy_use',
                inputs_in_col = 'energy_source'
            )

        vprint(type='end')

    def calculate_emissions(self, module, attr:str, inputs_in_col:str):

        data = module.data_attr.get(attr)
        if type(data.columns) is pd.Index:
            data.columns = index_to_multi(data.columns)

        # Add compounds to input use dataframe
        res = data.reindex(
            pd.MultiIndex.from_tuples(
                [idx+tuple([cp]) for idx in data.columns for cp in self.data.index.get_level_values('compound').unique()],
                names = data.columns.names + ['compound']
            ),
            axis = 1
        )

        # Get LCI data (emissions per unit input) and reindex to match input use dataframe.
        # Inputs/compounds without an emission factor defined (e.g. not connected to
        # ecoinvent and no user-defined 'emission' override) are treated as zero rather
        # than unknown, so they don't turn otherwise valid results into NaNs.
        lci = (
            self.data
            .rename_axis([inputs_in_col,'compound'])
            .reindex(res.columns.droplevel([c for c in res.columns.names if c not in [inputs_in_col,'compound'] ]))
            .fillna(0)
        )
        lci.index = res.columns

        # Multiply input use by emissions
        res = res.mul(lci, axis=1)

        # Add data attribute
        module.data_attr.add(
            res,
            name = attr+'_supply_chain_emissions',
            unit = 'kg/year',
            orig = 'InputsMgmt',
            desc = 'Supply chain emissions from input/energy use'
        )

def _ei_connect(ei_version, ei_model):
    settings = Settings()
    if not settings.username or not settings.password:
        with warnings.catch_warnings():
            # Stop before getpass can fall back to visible input.
            warnings.simplefilter('error', getpass.GetPassWarning)
            settings = Settings(
                username=settings.username or getpass.getpass('EcoQuery username (hidden): '),
                password=settings.password or getpass.getpass('EcoQuery password: '),
            )
    ep = EcoinventProcess(settings)
    ep.set_release(version=ei_version, system_model=ei_model)
    return ep

def _ei_get_files(version, system_model, path, missing):
    client_version = package_version('ecoinvent-interface')
    if Version(client_version) < Version('3.0'):
        raise RuntimeError(
            f'The active Python environment ({sys.executable}) has '
            f'ecoinvent-interface {client_version}, which uses the retired '
            'ecoQuery login flow. Select a notebook kernel with '
            'ecoinvent-interface 3.1 or install CIBUSmod\'s pinned version '
            'in the active environment.'
        )

    instructions = (
        f'For ecoinvent {version}/{system_model}, use the hidden prompts in an '
        f'interactive session or configure EI_USERNAME and EI_PASSWORD for '
        f'an account with access to that release. You can also place the '
        f'cumulative LCI exports in {path} as '
        f'ecoinvent-{version}-{system_model}-lci-<id>.xml.'
    )
    with ExitStack() as cleanup:
        # Version 3.1 includes the username in some of its log messages.
        client_logger = logging.getLogger('ecoinvent_interface')

        def omit_account_logs(record):
            return '\n    User:' not in record.getMessage()

        client_logger.addFilter(omit_account_logs)
        cleanup.callback(client_logger.removeFilter, omit_account_logs)
        try:
            ep = _ei_connect(version, system_model)
        except Exception as exc:
            raise RuntimeError(
                f'Could not open the ecoQuery release. Missing dataset IDs: '
                f'{", ".join(sorted(missing))}. {instructions}'
            ) from exc

        staging = Path(cleanup.enter_context(TemporaryDirectory(dir=path)))
        for number, (dataset_id, destination) in enumerate(missing.items(), start=1):
            progress = f'[{number}/{len(missing)}]'
            try:
                ep.select_process(dataset_id=dataset_id)
                downloaded = ep.get_file(
                    file_type=ProcessFileType.lci, directory=staging
                )
                activity_name, _, _, _ = _read_xml(downloaded)
                downloaded.replace(destination)
            except Exception as exc:
                raise RuntimeError(
                    f'Could not download or read cumulative LCI for ecoinvent '
                    f'dataset {dataset_id}. {instructions}'
                ) from exc
            print(f'{progress} Downloaded ecoinvent LCI for "{activity_name}" (id={dataset_id}).', flush=True)

def _read_xml(file_path):
    # Read xml file
    xml = minidom.parse(os.fspath(file_path))

    # Get activity name
    activity_name = xml.getElementsByTagName('activityName')[0].firstChild.nodeValue

    # Get geography
    geography_name = xml.getElementsByTagName('geography')[0] \
    .getElementsByTagName('shortname')[0].firstChild.nodeValue

    # Get reference unit
    intermediate_exchange = xml.getElementsByTagName('intermediateExchange')[0]
    reference_unit = ' '.join([
        intermediate_exchange.getAttribute('amount'),
        intermediate_exchange.getElementsByTagName('unitName')[0].firstChild.nodeValue,
        intermediate_exchange.getElementsByTagName('name')[0].firstChild.nodeValue,
    ])

    elementary_exchange = xml.getElementsByTagName('elementaryExchange')
    ee = [] # List to store elementary exchanges
    for element in elementary_exchange:
        # Get 'outputGroup' element
        output_group = element.getElementsByTagName('outputGroup')
        if len(output_group) == 1:
            # Make sure 'outputGroup' is 4 = flow to environment (??)
            if (int(output_group[0].firstChild.nodeValue)) == 4:
                # Get activity name
                name = element.getElementsByTagName('name')[0].firstChild.nodeValue
                # Get compartment
                compartment = element.getElementsByTagName('compartment')[0]\
                    .getElementsByTagName('compartment')[0].firstChild.nodeValue
                # Get unit of flow
                unit = element.getElementsByTagName('unitName')[0].firstChild.nodeValue
                # Get value
                value = element.getAttribute('amount')

                ee.append({
                    'ecoinvent_compartment':compartment,
                    'compound':name,
                    'ecoinvent_unit':unit,
                    'value':float(value)
                })



    return (activity_name, geography_name, reference_unit, ee)
