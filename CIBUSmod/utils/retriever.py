import os
import time
import weakref
import warnings
import pandas as pd
import numpy as np
import itertools
from openpyxl import load_workbook
import inspect

from .misc import inv_dict, index_to_multi

EMPTY = float("nan")

class ParameterRetriever:
    '''Class that retrieves parameters from an Excel file based on a flexible filtering approach.
    The Excel file needs to include a sheet named 'default' with columns named 'parameter' and 'value'
    including parameter names and corresponding values. Any filter columns should be named 'f_<name>'.
    Any other columns are not used by the ParameterRetriever. All rows without a value in the 'parameter'
    column are also ignored allowing e.g. headings in the parameter sheets.

    Parameters
    ----------
    name : str
        Name of the Excel file (excluding the .xlsx file extension) in the 'default data' folder storing
        parameter values.'''

    instances = weakref.WeakSet() # WeakSet of all ParameterRetriever instances
    data_path_default = None # Path to default data
    data_path_scenarios = None # Path to scenario data

    @classmethod
    def set_data_folder(cls, path, default_path=None, scenarios_path=None):
        # Set data path
        cls.data_path = os.path.abspath(path)

        # Set default data path
        if default_path is not None:
            cls.data_path_default = os.path.abspath(default_path)
        else:
            cls.data_path_default = os.path.join(cls.data_path, 'default')

        # Set scenario data path
        if scenarios_path is not None:
            cls.data_path_scenarios = os.path.abspath(scenarios_path)
        else:
            cls.data_path_scenarios = os.path.join(cls.data_path, 'scenarios')

        # Read relation tables
        cls.update_relation_tables()

    @classmethod
    def get_rel(cls,from_col='',to_col=''):
        '''Returns a dict with values in 'from_col' as keys and 'to_col' as values'''

        try:
            rel = cls.relation_tables[from_col]
        except KeyError:
            sheet_dict = {
                c:t
                for t in cls.relation_tables
                for c in cls.relation_tables[t].columns
            }
            rel = cls.relation_tables[sheet_dict[from_col]]

        if len(set(rel[from_col])) < len(set(rel[to_col])):
            raise ValueError(f'Only one-to-one or many-to-one relations are allowed. Did you mean from_col={to_col}, to_col={from_col}?')

        return rel[[from_col,to_col]].set_index(from_col).to_dict()[to_col]

    @classmethod
    def update_relation_tables(cls):
        path = os.path.join(cls.data_path,'relation_tables.xlsx')
        try:
            cls.relation_tables = _excel_reader(
                path,
                sheet_name=None, dtype=str
            )
        except FileNotFoundError:
            warnings.warn(f"Could not update relation tables. '{str(path)}' not found.")

    @classmethod
    def update_all_parameter_values(cls,scenario_workbooks=None,year=None,modules='all',pars='all'):
        """Class method to update parameter values for all ParameterRetriever objects based on supplied scenario workbook(s)
        and year.

        See more details in ParameterRetriever.update_parameter_values()
        
        Parameters
        ----------
        scenario_workbooks : str or list of str, default None
            Name(s) of scenario workbooks to update parameter values according to. Workbooks later in the list
            will override earlier workbooks if the same parameter value is changed in multiple scenario workbooks.
        year : str or int, default None
            Year to update parameter values to
        modules : str or list of str, default 'all'
            Name(s) of module(s) to update. If modules='all', all available modules are updated
        pars : str, list of str or dict, default 'all'
            Parameters to update. If pars='all', all available parameters will be updated. If a dict is supplied it
            should have the form {module name : pars} where pars is a str or list of str of parameters to update.
            For modules not in the dict, all parameter values are updated.
            
        Returns
        -------
        Nothing. Updates all ParameterRetriever parameter values."""

        # Update relation tables
        cls.update_relation_tables()

        if modules != 'all':
            if not isinstance(modules,list):
                modules = [modules]
        else:
            modules = [m.name for m in cls.instances]

        for pr in cls.instances:
            if pr.name in modules:
                if isinstance(pars, dict):
                    try:
                        pars_ = pars[pr.name]
                    except KeyError:
                        # If module not in pars dict all pars are updated
                        pars_ = 'all'
                else:
                    pars_ = pars

                pr.update_parameter_values(scenario_workbooks,year,pars_)
            else:
                # Update to default data
                pr.update_parameter_values()

        # Check data integrity
        cls.check_data_integrity()

    @classmethod
    def compare_scenarios(
        cls,
        scn1: dict | None = None,
        scn2: dict | None = None,
        year1: str | int | None = None,
        year2: str | int | None = None,
    ) -> dict[str, pd.DataFrame]:
        """Class method to compare parameter values between two scenarios across all
        ParameterRetriever instances.

        Parameters values are first updated according to 'scn1'/'year1' (using
        ParameterRetriever.update_all_parameter_values()) and the resulting data is
        temporarily stored for each instance. Parameter values are then updated
        according to 'scn2'/'year2' and compared against the stored 'scn1' data.

        Differences in the set of index (filter) levels between 'scn1' and 'scn2' data
        (e.g. new filter columns or rows added in 'scn2') are handled by aligning on
        whatever index levels are shared between the two, so rows/levels only present
        in one of the two scenarios are still included in the comparison.

        Parameters
        ----------
        scn1 : dict or None, default None
            Scenario definition as returned by Session.__getitem__() (i.e. Session[<scn name>]),
            i.e. a dict with keys 'scenario_workbooks', 'modules' and 'pars', see
            ParameterRetriever.update_all_parameter_values(). If None, default parameter
            values are used as baseline.
        scn2 : dict or None, default None
            see 'scn1'.
        year1 : str or int or None, default None
            Year to update parameter values to for 'scn1'. Ignored if 'scn1' is None.
            Must be str or int if 'scn1' is not None.
        year2 : str or int or None, default None
            see 'year1'

        Returns
        -------
        dict
            Dict with ParameterRetriever module name(s) as keys and pandas.DataFrame(s) of
            changed parameter values as values, with columns 'scn1' and 'scn2' holding the
            respective values and the remaining (filter/parameter) columns forming the index.
            Modules with no differences between 'scn1' and 'scn2' are not included.
            
        Note
        ----
        Only parameter changes in instantiated modules can be compared."""

        # Update to scn1 and temporarily store resulting data for all instances
        scn1 = scn1 or {}
        cls.update_all_parameter_values(
            scenario_workbooks=scn1.get('scenario_workbooks'),
            year=year1,
            modules=scn1.get('modules', 'all'),
            pars=scn1.get('pars', 'all'),
        )
        scn1_data = {pr.name: pr.data for pr in cls.instances}

        # Update to scn2
        scn2 = scn2 or {}
        cls.update_all_parameter_values(
            scenario_workbooks=scn2.get('scenario_workbooks'),
            year=year2,
            modules=scn2.get('modules', 'all'),
            pars=scn2.get('pars', 'all'),
        )

        # Compare scn1 and scn2 data for each instance
        result = {}
        for pr in cls.instances:
            diff = _diff_parameter_data(scn1_data[pr.name], pr.data)
            if len(diff) > 0:
                result[pr.name] = diff

        return result

    @classmethod
    def check_data_integrity(cls):
        '''Class method to check data integrity across all ParameteRetriever instances and warn if problems are detected'''

        # Get all filter levels and values in data
        levels_and_values_in_data = _get_filter_levels_and_values(cls.instances)

        # Check for missing filter values in relation tables
        levels_in_rel_tables = cls.relation_tables.keys()
        difs = {}
        for lvl in levels_in_rel_tables:
            values_in_data = levels_and_values_in_data.get(lvl, set())
            values_in_rel_tables = cls.relation_tables[lvl][lvl]
            dif = set(values_in_data) - set(values_in_rel_tables)
            if len(dif)>0:
                difs.update({lvl : dif})
        if len(difs)>0:
            str = '\n'.join(["Missing for '" + lvl + "': '" +"', '".join(dif) + "'" for lvl, dif in difs.items()])
            warnings.warn(f"""
-----------------------------------------------------------------------------
Some filter values included in data were not available in relation_tables.xlsx.
{str}
------------------------------------------------------------------------------""")

        # Check for crops/ species, breeds not in x0_crops/ x0_animals
        # (skipped if the Regions module has not been instantiated)
        regions_prs = [pr for pr in cls.instances if pr.name == 'Regions']
        if len(regions_prs) == 0:
            return None
        regions_pr = regions_prs[0]

        # crops not in x0_crops
        dif = levels_and_values_in_data.get('crop', set()) - set(regions_pr.get_unique('crop', qry="parameter == 'x0_crops'"))
        if len(dif)>0:
                warnings.warn(f"""
--------------------------------------------------------------------------------------------
Data includes crop(s) without an x0 area specified through 'x0_crops' in the Regions module.
Missing: '{"', '".join(dif)}'
--------------------------------------------------------------------------------------------""")

        # species/breed not in x0_animals
        dif_sp = levels_and_values_in_data.get('species', set()) - set(regions_pr.get_unique('species', qry="parameter == 'x0_animals'"))
        dif_br = levels_and_values_in_data.get('breed', set()) - set(regions_pr.get_unique('breed', qry="parameter == 'x0_animals'"))
        if len(dif_sp)>0 | len(dif_br)>0:
                warnings.warn(f"""
---------------------------------------------------------------------------------------------------------------
Data includes species and/or breed(s) without an x0 number specified through 'x0_animals' in the Regions module.
Missing species: '{"', '".join(dif_sp)}'
Missing breed(s): '{"', '".join(dif_br)}'
---------------------------------------------------------------------------------------------------------------""") 

        return None

    @classmethod
    def qry_stats(cls):
        import copy
        sub_dfs = []
        set_time_all = 0
        for mod in cls.instances:
            set_time_all += mod.set_time
            sub_df = pd.DataFrame(mod.qry_log)
            sub_df.insert(0, 'module', mod.name)
            sub_dfs += [sub_df]

        df = pd.concat(sub_dfs).set_index(['module','param'])

        qt = df['time'].sum()
        qm = round(np.floor(qt/60))
        qs = round(qt - qm*60)

        sm = round(np.floor(set_time_all/60))
        ss = round(set_time_all - sm*60)

        print(f"Total time setting filters: {sm} min {ss} sec")
        print(f"Total time querying parameters: {qm} min {qs} sec")

        return df

    def __init__(self, name, **kwargs):

        ParameterRetriever.instances.add(self)
        self.name = name

        # Read parameter dataframe with all columns as str except the 'value' column
        path = os.path.join(self.data_path_default, self.name + '.xlsx')
        self.data = _read_xl(path,'default')

        self.filters = {}
        self.qry_log = []
        self.set_time = 0

        self.set(**kwargs)

    def __repr__(self):

        str1 = "\n".join([
            f"{key.replace('f_','')} : {str(value[0]) if len(value)==1 else 'List of ' + str(len(value))}"
            for key,value in  self.filters.items()
        ])
        unique_pars = self.data.index.get_level_values("parameter").unique()
        str2 = ", ".join(unique_pars[:min(len(unique_pars),10)]) + (" ..." if len(unique_pars) > 10 else "")

        return f"""
ParameterRetriever object with {len(self.data)} parameters in total.

Filters
-------
{str1}

Parameters
----------
{str2}
"""

    def __len__(self):
        return self.max_filter_length

    @property
    def data(self):
        return self._data

    @data.setter
    def data(self, value):
        # Clear cache of parameter subsets used by _get_parameter_values()
        # whenever data is replaced
        self._data = value
        self._reset_cache()

    def _reset_cache(self):
        '''Clear cache of parameter subsets used by _get_parameter_values() and
        store a snapshot of data used to detect in-place edits'''
        self._problem_data_cache = {}
        self._cache_index = self._data.index
        self._cache_values = self._data.to_numpy().copy()

    def _validate_cache(self):
        '''Clear cache if data has been edited in place since the cache was built.
        Value edits (e.g. data.loc[...] = x, data.update()) are detected by comparing
        values with the snapshot and structural edits (e.g. drop(inplace=True) or
        adding rows) by the index object being replaced.'''
        try:
            unchanged = (
                self._data.index is self._cache_index
                and np.array_equal(self._data.to_numpy(), self._cache_values, equal_nan=True)
            )
        except TypeError:
            # E.g. values changed to non-numeric dtype
            unchanged = False
        if not unchanged:
            self._reset_cache()

    def set(self, **kwargs):
        '''Method to set filter values. Filters are supplied as keyword arguments and applies to columns in the Excel sheet
        named 'f_<key>'. If filters not present in the Excel sheet columns are supplied those are ignored and a warning is
        printed.

        Parameters
        ----------
        **kwargs : str or list of str
            If lists are supplied these need to have equal lengths (also to previously supplied filters) or length 1

        Returns
        -------
        Nothing. Updates the ParameterRetriever filters.'''
        t0 = time.process_time()
        # Set filter values supplied
        for key, value in kwargs.items():
            self.filters.update(
                {'f_'+key : value if not isinstance(value, str) else [value]}
            )

        # Get length of filter values
        filter_lens = [len(v) for v in self.filters.values()]
        distinct_filter_lens = set(filter_lens)
        self.max_filter_length = max(distinct_filter_lens) if len(self.filters) > 0 else 0

        if len(self.filters) == 0:
            self.selection = None
            return None

        if len(distinct_filter_lens) > 2 or (distinct_filter_lens == 2 and 1 not in distinct_filter_lens):
            # Raise error if any filter array is longer than 1 and shorter than the maximum filetr array length
            for key in kwargs.keys():
                self.filters.pop('f_'+key, None)
            raise ValueError('Lists of differing lengths supplied as filters')

        # Create selection index broadcasting length-1 filters
        self.selection = pd.MultiIndex.from_frame(
            pd.DataFrame(
                {
                    col: (labels * self.max_filter_length if len(labels) == 1 else labels)
                    for col, labels in self.filters.items()
                }
            )
        )

        self.set_time += time.process_time() - t0

    def clear(self):
        self.filters = {}
        self.set()

    def remove(self,keys):
        if not isinstance(keys, list):
            keys = [keys]
        for key in keys:
            try:
                self.filters.pop('f_'+key, None)
            except:
                pass

        self.set()

    def has_parameter(self, parameter):
        """Return whether the loaded data contains the parameter, regardless of filters."""
        return parameter in self.data.index.get_level_values('parameter')

    def get(self, parameter, warn_if_nan = True, **kwargs):
        '''Method to get values of a parameter under the set filters.

        Parameters
        ----------
        parameter : str
            Name of the parameter to be retrieved
        **kwargs
            Keyword arguments to be passed on as filters to ParameterRetriever.set()

        Returns
        -------
        numpy.ndarray with length equal to the length of filter values. containing the parameter values for the defined filters '''

        self.set(**kwargs)

        t0 = time.process_time()

        # Get class and method or function calling get()
        frame = inspect.currentframe() # Get the current stack frame
        while True:
            frame = frame.f_back
            if frame.f_code.co_name in ['get_from_frame', '<listcomp>']:
                continue
            else:
                break
        caller_name = frame.f_code.co_name  # Method/function name
        caller_self = frame.f_locals.get("self", None)
        if caller_self:
            caller_class = caller_self.__class__.__name__ # Class name
            caller_str = '.'.join([caller_class, caller_name])
        else:
            caller_str = caller_name

        self.qry_log += [{'param' : parameter, 'lvls' : list(self.filters), 'caller':caller_str, 'time' : np.nan}]

        self._validate_cache()
        result = _get_parameter_values(self.data, self.selection, parameter, self._problem_data_cache)

        # If NaNs are return print warning and some useful information
        if warn_if_nan and np.isnan(result).any():
            if self.selection is None:
                warnings.warn(f"NaN returned! No filters supplied and could not find a default value for '{parameter}' in {self.name}.xlsx.")
            elif np.isnan(result).all():
                str1 = f"NaNs returned! No value for '{parameter}' found in '{self.name}'.xlsx matching any of the supplied filters (n={len(self.selection)}): \n----------\n"
                n = min([len(self.selection),5])
                str2 = "\n----------\n".join([
                    "\n".join([
                        key + " = " + str(val)
                        for key,val in zip(self.selection.names, sel)
                    ])
                    for sel in self.selection[0:n]
                ]) + ("\n ..." if n<len(self.selection) else "")
                warnings.warn(str1+str2)
            else:
                nan_sel = self.selection[np.isnan(result)]
                str1 = f"NaNs returned! No value for '{parameter}' found in '{self.name}'.xlsx for some of the supplied filters (n={len(nan_sel)}): \n----------\n"
                n = min([len(nan_sel),5])
                str2 = "\n----------\n".join([
                    "\n".join([
                        key + " = " + str(val)
                        for key,val in zip(nan_sel.names, sel)
                    ])
                    for sel in nan_sel[0:n]
                ]) + ("\n ..." if n<len(nan_sel) else "")
                warnings.warn(str1+str2)

        # Make sure that length of result match length of selection
        # in cases where only filters not in data are used
        if self.selection is not None:
            sel_len = len(self.selection)
            if len(result) != sel_len:
                assert len(result) == 1
                result = np.repeat(result, sel_len)

        # Add time to qry log
        self.qry_log[-1]['time'] = time.process_time() - t0
        
        return result

    def get_from_frame(self,parameter,df,**kwargs):
        '''Get parametervalues based on index and columns in supplied pandas.DataFrame'''

        if min(df.shape)<1:
            # If empty DataFrame no parameter valuse can be returned
            # --> return the empty DataFrame
            return df.copy()

        row_names = df.index.names
        col_names = df.columns.names

        filters = pd.merge(
            df.index.to_frame(index=False),
            df.columns.to_frame(index=False),
            how='cross'
        )
        # Make dict
        filters = {lvl:filters.loc[:,lvl].tolist() for lvl in row_names+col_names}

        result = pd.DataFrame(filters)

        try:
            result['value'] = self.get(parameter,**filters,**kwargs)
        except ValueError:
            # remove all filters with length > 1 and try again
            for key in list(self.filters):
                if len(self.filters[key])>1:
                    self.filters.pop(key, None)
            # TODO Does this actually work? I.e. we refer to filters here, instead of
            # self.filters. Potential bug.
            result['value'] = self.get(parameter,**filters,**kwargs)

        result = result.pivot(index=row_names,columns=col_names,values='value')

        return result.align(df, join='right')[0]

    def update_parameter_values(self,scenario_workbooks=None,year=None,pars='all'):
        '''Method to update parameter values in ParameterRetriever according to specified scenario workbook(s) and year.
        
        New parameter values are stored in a separate Excel file named '<scenario name>.xlsx' in a sheet with the
        same name as default parameter workbook. In the scenario sheet new values are defined in year columns with
        column names on the format 'y_<year>'. New parameter values can be defined in the Excel sheet for arbitrary
        years and the method linearly interpolates values between defined years.

        Values can be defined in ralative (i.e. a factor to multiply the default value with) or absolute terms by
        writing 'rel' or 'abs' respectively in a separate column named 'val_is'.

        If val_is = 'rel' or 'abs', scenario values can be more general than default values (i.e. apply to several default values) but not
        more specific. Adding new values is possible by specifying val_is = 'new'. These rows are appended to the default data as they are.
        
        Parameters
        ----------
        scenario_workbooks : str or list of str, default None
            Name(s) of scenario workbooks to update parameter values according to. Workbooks later in the list
            will override earlier workbooks if the same parameter value is changed in multiple scenario workbooks.
        year : str or int, default None
            Year to update parameter values to
        pars : str or list of str, default 'all'
            Parameters to update. If pars='all', all available parameters will be updated.

        Returns
        -------
        Nothing. Updates ParameterRetriever parameter values.'''

        # Check pars input
        if pars != 'all':
            if not isinstance(pars,list):
                pars = [pars]

        # Get path to default data
        def_path = os.path.join(self.data_path_default, self.name + '.xlsx')

        if scenario_workbooks is None:
            self.data = _read_xl(def_path,'default')
            return

        year = int(year)
        if isinstance(scenario_workbooks,str):
            scenario_workbooks = [scenario_workbooks]

        # Read default parameter values
        data = _read_xl(def_path,'default')
        # Create pd.Series for updated parameter values
        updated_data = data.copy()
        # Create list to store data with val_is='new'
        # which is appended last
        new_data = []

        # Go through all scenarios in consucutive orderd.
        # If the same parameter is updated in multiple scenarios
        # only the scenario that is latest in the list will have
        # an effect.
        for scn_wb in scenario_workbooks:

            # Get path to scenario data
            scn_path = os.path.join(self.data_path_scenarios, scn_wb + '.xlsx')

            if not os.path.isfile(scn_path):
                # If file does not exist print warning and continue
                warnings.warn(f"No scenario data workbook found on path {scn_path}")
                continue

            # Read scenario parameter values
            try:
                scn_data_raw = _read_xl(scn_path,self.name)
            except ValueError as e:
                if e.args[0] == f"Worksheet named '{self.name}' not found":
                    # If sheet does not exist don't update anything
                    continue
                else:
                    raise e
                
            scn_data = scn_data_raw.copy()

            # Select parameters to update
            if pars != 'all':
                scn_data = scn_data[scn_data.index.get_level_values('parameter').isin(pars)]

            # If xlsx and sheet was found but contained no parameters, move to next scenario
            if len(scn_data) == 0:
                continue

            # Interpolate scenario parameter values for 'year'
            # Drop 'y_' prefix in columns and convert to int
            scn_data.columns = scn_data.columns.str.replace('y_','').astype(int)
            # Add missing years
            scn_data = scn_data.reindex(
                pd.Index(
                    range(
                        min(scn_data.columns.min(), year),
                        max(scn_data.columns.max(), year)+1
                    )
                ), axis=1
            )

            # Interpolate values for intermediate years and if neededpropagate first/last value of a
            # parameter backward/forward.
            scn_data = scn_data.interpolate(axis=1, limit_direction='forward')

            # Interpolation example:
            # ---------------------        ----------------------------------------------------------------------
            # par  2000  2005  2010  --->  par   2000  2001  2002  2003  2004  2005  2006  2007  2008  2009  2010
            # A    nan   1.0   1.5   --->  A     nan   nan   nan   nan   nan   1.0   1.1   1.2   1.3   1.4   1.5
            # B    1.0   1.5   nan   --->  B     1.0   1.1   1.2   1.3   1.4   1.5   1.5   1.5   1.5   1.5   1.5
            # C    1.0   0.5   1.0   --->  C     1.0   0.9   0.8   0.7   0.6   0.5   0.6   0.7   0.8   0.9   1.0
            # ---------------------        ----------------------------------------------------------------------

            # Select year
            scn_data = scn_data[year].rename('value')

            # Create series to keep track of the value of val_is
            # coded to integers; rel=1, abs=2, drop=3, new=4
            scn_data_val_is = pd.Series(
                scn_data.index.get_level_values('val_is'),
                index=scn_data.index
            ).replace({
                'rel' : 1,
                'abs' : 2,
                'drop' : 3,
                'new' : 4
            })

            # Create series to keep track of accessed rows in scenario data workbook
            scn_data_rows = pd.Series(
                range(len(scn_data)),
                index=scn_data.index
            )
            accessed_rows = []

            # Drop scenario data rows with val_is='new' (4) (handled later)
            # and drop the val_is index level
            scn_data_ = scn_data.drop(4, level='val_is', errors='ignore').droplevel(level='val_is')
            scn_data_val_is_ = scn_data_val_is.drop(4, level='val_is', errors='ignore').droplevel(level='val_is')
            scn_data_rows_ = scn_data_rows.drop(4, level='val_is', errors='ignore').droplevel(level='val_is')
            
            # Go through parameters in scenario and update values
            for parameter in scn_data_.index.unique('parameter'):
            
                # Create selection
                try:
                    if isinstance(data.index, pd.MultiIndex):
                        selection = data.xs(parameter, level='parameter', drop_level=False).index
                    else:
                        selection = data.loc[[parameter]].index
                except KeyError:
                    continue
                scn_selection = selection.droplevel('parameter')
            
                # If no filter columns in scenarios sheet (i.e. values to update parameters apply universaly)
                # then make sure that only one value is found and update accordingly
                if len(scn_data_.index.names)==1:
                    assert np.isscalar(scn_data_.xs(parameter))
                    values = pd.Series(
                        scn_data_.xs(parameter),
                        index=selection
                    )
                    val_is = pd.Series(
                        scn_data_val_is_.xs(parameter),
                        index=selection
                    )
                    # Get accessed rows
                    accessed_rows.append(
                        np.atleast_1d(scn_data_rows_.xs(parameter))
                    )
                else:
                    # Check for rows with identical filter columns
                    scn_data_.index[scn_data_.index.duplicated()]
                    # Drop selection levels not in scenario filter columns
                    for lvl in (set(selection.names) - set(scn_data_.index.names)):
                        scn_selection = scn_selection.droplevel(lvl)
            
                    # Get scenario values
                    values = pd.Series(
                        _get_parameter_values(scn_data_, scn_selection, parameter),
                        index=selection
                    )
                    # Get corresponding val_is
                    val_is = pd.Series(
                        _get_parameter_values(scn_data_val_is_, scn_selection, parameter),
                        index=selection
                    )
                    # Get accessed rows
                    accessed_rows.append(
                        np.unique(_get_parameter_values(scn_data_rows_, scn_selection, parameter))
                    )
            
                # If in relative terms (i.e. val_is='rel' (1)), multiply
                # with original value. If not, retain scenario data as is
                values = values.where(val_is!=1, data.loc[selection] * values)
            
                # Drop rows from updated data corresponding to those
                # that returned av value from the scenario data and
                # val_is='drop' (3)
                updated_data = updated_data.loc[~updated_data.index.isin(values.loc[val_is==3].dropna().index)]
            
                updated_data.update(values)
            
            if 'new' in scn_data.index.get_level_values('val_is'):
                # Get data with val_is='new' (4)
                new_data.append(
                    scn_data.xs('new', level='val_is')
                )
                # Get accessed rows
                accessed_rows.append(
                    np.atleast_1d(scn_data_rows.xs('new', level='val_is'))
                )
                    
            # Check for data in scenario data workbook that was not accessed
            not_accessed_data = scn_data_raw.loc[scn_data_rows.index[~scn_data_rows.isin(np.concatenate(accessed_rows))], :]
            if len(not_accessed_data) > 0:
                warnings.warn(
f"""
Some scenario parameter value(s) did not match any default parameter value and thus did not have any effect. Check scenario data workbook!
Module: '{self.name}'
Scenario workbook: {scn_path}
----------------
{not_accessed_data.to_string()}
----------------
"""
                )

        if len(new_data) > 0:

            # Join all new data as DataFrames
            all_new_data = pd.concat([
                d.reset_index() for d in new_data
            ])

            # Get filter columns
            filter_cols = [c for c in all_new_data.columns if 'f_' in c]

            # If duplicated filters found keep last (i.e. from last scenario workbook)
            all_new_data.drop_duplicates(subset=filter_cols+['parameter'], keep='last', inplace=True)

            # Join with rest of data as DataFrames
            updated_data = pd.concat([
                updated_data.reset_index(),
                all_new_data
            ])

            # Get filter columns
            filter_cols = [c for c in updated_data.columns if 'f_' in c]

            # If any duplicated filters raise error
            if updated_data.duplicated(subset=filter_cols+['parameter']).any():
                raise ValueError(
f"""
Trying to update parameter values with val_is='new' resulted in
one or more parameter(s) with identical filter columns.
Check scenario data workbooks!
Module: '{self.name}'
"""
                )

            # Covert back to Series
            updated_data = updated_data.set_index(filter_cols+['parameter'])['value']

        # Store final updated data
        self.data = updated_data


    def get_unique(self,filter,qry=None):
        '''Get unique values for specified filter(s) in parameter Excel sheet

        Parameters
        ----------
        filter : str or list of str
            filter(s) to get unique values for
        qry : str
            An optional query string filter the parameter sheet before finding
            unique filter values

        Returns
        -------
        numpy.array of unique values for filter if a str is supplied or
        pandas.DataFrame of unique combinations of filter (non-NaN) values with filter names as columns
        '''
        if qry is not None:
            df = self.data.reset_index().query(qry)
        else:
            df = self.data.reset_index()

        if isinstance(filter, list):
            res = df[['f_'+f for f in filter]].dropna(how='any').drop_duplicates()
            res.columns = filter
            return res
        else:
            res = df['f_'+filter].unique()
            return res[~pd.isna(res)]

def _read_external_sheet(path,parameter):

    file_ext = os.path.splitext(path)[1]
    if file_ext == '.csv':
        reader = pd.read_csv
    elif file_ext == '.xlsx':
        reader = _excel_reader
    else:
        raise ValueError(f"Supplied path had file extension {file_ext}, only .csv or .xlsx allowed")

    df = reader(path, dtype=str)

    cell1 = df.columns[0]
    if cell1.startswith('cols_as_filter'):
        # If 'cols_as_filter' keyword found in first cell
        # then stack data
        df = reader(path, dtype=str, header=1)
        df.columns.name = cell1.replace('cols_as_filter: ','')
        f_cols = [c for c in df.columns if c.startswith("f_")]
        df = (
            df
            .set_index(f_cols)
            .loc[:,lambda x: ['Unnamed' not in c for c in x.columns]] # Drop columns without header before stacking
            .stack()
            .rename(parameter)
            .to_frame()
            .reset_index()
        )

    if parameter not in df.columns:
        raise ValueError(f"'{parameter}' not found in '{path}'")
    f_cols = [c for c in df.columns if c.startswith("f_")]

    df = df.rename({parameter:'value'}, axis=1)
    df['parameter'] = parameter

    return df.loc[:,f_cols+['parameter','value']].dropna(subset="value")

def _excel_reader(
        io,
        sheet_name = 0,
        **kwargs
    ):
    '''Calls pandas.read_excel() and tries to solve PermissionError if it occurs.'''
    try:
        return pd.read_excel(io, sheet_name, **kwargs)
    except PermissionError:
        # If PermissinError is thrown this is likely because Windows blocks read
        # (e.g. if the file is in a OneDrive fodler). Try open as shared. This
        # will likely fail for other OS.
        src = io

        import win32file
        import win32con
        import io

        # Open file with shared read/write so Excel won’t block us
        handle = win32file.CreateFile(
            src,
            win32con.GENERIC_READ,
            win32con.FILE_SHARE_READ | win32con.FILE_SHARE_WRITE | win32con.FILE_SHARE_DELETE,
            None,
            win32con.OPEN_EXISTING,
            0,
            None
        )

        # Read the file bytes manually
        _, data = win32file.ReadFile(handle, 10_000_000)  # read up to ~10MB; increase if needed
        handle.Close()

        # Load workbook from bytes in memory
        bio = io.BytesIO(data)
        return pd.read_excel(bio, sheet_name, **kwargs)

def _read_xl(path,sheet):
    idx = pd.IndexSlice
    # Read xl and set value columns to type float
    df = _excel_reader(path, sheet_name=sheet, dtype=str)

    # Get parameters from any referenced external sheets
    if sheet=='default':

        # Get rows with reference to external sheets (csv or xlsx)
        to_read_external = df.value.str.contains(r'\.csv|\.xlsx', case=False, na=False)
        external_sheets_to_read = df.loc[to_read_external,idx['parameter','value']]

        # Drop rows refering to external sheets from df
        df = df.loc[~to_read_external]

        # Read external sheets and append to df
        for parameter,external_file in external_sheets_to_read.values:

            external_sheet_path = os.path.join(os.path.dirname(path),external_file)
            df_external_sheet = _read_external_sheet(external_sheet_path,parameter)

            df = pd.concat([df,df_external_sheet])

    # Only retain filter column(s), parameter column and value column(s)
    index_cols = [c for c in df.columns if c.startswith("f_") or c=="val_is"]
    value_cols = "value" if "value" in df.columns else [c for c in df.columns if c.startswith("y_")]

    df = (
        df.loc[lambda d: d["parameter"].notnull()]
        #.loc[lambda d: d["value"].notnull()]
        .set_index(index_cols + ["parameter"])[value_cols]
        .astype(float)
    )

    # Go thorough any filter columns with a ':', which indicates that these
    # are expresed on som aggregated level and should be translated
    # using relation tables.
    rel_filters = [f for f in df.index.names if ':' in f]
    if len(rel_filters)>0:

        # If df is a Series make DataFrame
        if isinstance(df, pd.Series):
            df = df.rename(value_cols).to_frame()

        for rf in rel_filters:
            # Get aggregated and target filter names
            f_from = rf.split(':')[0][2:]
            f_to = rf.split(':')[1]
            rel = inv_dict(ParameterRetriever.get_rel(f_to,f_from))

            # If target filter column does not exist create it
            if 'f_'+f_to not in df.index.names:
                df_ = df.copy()
                df_['f_'+f_to] = np.nan
                df_ = df_.set_index('f_'+f_to, append=True)
                df = df_

            # Get rows
            df_w_rf = df.loc[~df.index.get_level_values(rf).isna(),:]
            df = df.loc[df.index.get_level_values(rf).isna(),:]
            # Make sure that the target filter column is empty
            if not df_w_rf.index.get_level_values('f_'+f_to).isna().all():
                raise Exception('Target filter column has values')

            # Get index of relative filter and target filter
            rf_i = df.index.names.index(rf)
            tf_i = df.index.names.index('f_'+f_to)

            # Create new df where data values are propagaed across target filter values
            new_df = pd.DataFrame.from_dict(
                {
                    tuple(
                        list(idx[:tf_i]) +
                        [f] +
                        list(idx[tf_i+1:])
                    ) : v
                    for idx, v in zip(df_w_rf.index, df_w_rf.values)
                    for f in rel[idx[rf_i]]
                },
                orient = 'index'
            )
            new_df.index = pd.MultiIndex.from_tuples(new_df.index, names = df.index.names)
            if new_df.shape[1] > 0: # To avoid failing if filter column with ':' has no values
                new_df.columns = value_cols if isinstance(value_cols, list) else [value_cols]

            # Remove any rows with identical filters as rows in the big df
            sel = [
                tuple(
                    list(idx[:rf_i]) +
                    [np.nan] +
                    list(idx[rf_i+1:])
                ) not in df.index
                for idx in
                new_df.index
            ]
            new_df = new_df[sel]

            # Add new data to df and drop aggregated filter level
            df = pd.concat([df,new_df])
            df = df.droplevel(rf)

        # Make sure that 'parameter' is the last level in index.
        par_i = df.index.names.index('parameter')
        df = df.reorder_levels(df.index.names[:par_i]+df.index.names[par_i+1:]+[df.index.names[par_i]])

        # Convert back to Series if value_cols not a list
        if not isinstance(value_cols, list):
            df = df[value_cols]

    # Raise error if duplicates found and print some usefull info
    if 'val_is' in df.index.names:
        dup = df.droplevel('val_is').index[df.droplevel('val_is').index.duplicated()] \
            .to_frame(index=False).dropna(axis=1)
    else:
        dup = df.index[df.index.duplicated()] \
            .to_frame(index=False).dropna(axis=1)
    if len(dup)>0:
        raise ValueError(f"""
One or more parameter(s) in '{path}' have identical filter columns (n={len(dup)}):
{dup}
        """)


    return df

def _get_problem_data(data, index_cols, parameter):
    if not isinstance(data, pd.Series):
        raise ValueError("data should be a pandas.Series")
    if unknown_columns := set(index_cols) - set(data.index.names):
        raise ValueError(f"did not find index columns {unknown_columns} in data index")

    problem_data = data.xs(parameter, level="parameter")

    # Only chose rows where levels not filtered for are empty
    # If this is not possible return None
    null_cols = set(problem_data.index.names) - set(index_cols)
    for col in null_cols:
        if EMPTY in problem_data.index.get_level_values(col):
            problem_data = problem_data.xs(EMPTY, level=col)
        else:
            return None

    # Drop levels that are not filtered for
    for lvl in problem_data.index.names:
        if (problem_data.index.nlevels > 1) & problem_data.index.get_level_values(lvl).isna().all():
            problem_data = problem_data.droplevel(lvl)

    if len(problem_data.index.names) > 1:
        problem_data = problem_data.reorder_levels([c for c in index_cols if c in problem_data.index.names]) # NEW!!! [c for c in index_cols if c in problem_data.index.names]

    return problem_data


def _select_with_defaults(data, index, columns_to_take_default):
    partial_data = data
    partial_index = index

    for col in columns_to_take_default:
        try:
            partial_data = (
                partial_data.xs(EMPTY, level=col)
                if isinstance(partial_data.index, pd.MultiIndex)
                else partial_data[EMPTY]
            )
        except KeyError:
            # There is no default/empty key in this index column, which means
            # that ignoring the column is not possible.
            return partial_data[[]]
        try:
            partial_index = partial_index.droplevel(col)
        except ValueError:
            # Can't drop last level so don't
            partial_data = pd.Series(partial_data, index=partial_index.get_level_values(0))

    if len(partial_index.names) == 1:
        partial_index = partial_index.get_level_values(0) # pd.MultiIndex --> pd.Index

    partial_result = partial_data.reindex(partial_index).set_axis(index)

    return partial_result


def _select_allowing_any_k_defaults(data, index, k, patterns=None):
    # Generate all the (n choose k) ways to have k default columns
    # (if patterns is supplied, only those matching an empty-pattern in data)
    combinations = [
        default_cols
        for default_cols in itertools.combinations(index.names, k)
        if patterns is None or tuple(n in default_cols for n in index.names) in patterns
    ]
    if len(combinations) == 0:
        # No combination can match anything
        return pd.Series(dtype=float)

    results = pd.concat(
        [
            _select_with_defaults(data, index, default_cols)
            for default_cols in combinations
        ],
        axis=1,
    )
    exactly_one_result = results.notnull().sum(axis=1) == 1

    # Get elements with exactly one result
    results = results[exactly_one_result].sum(axis=1)

    return results

def _select_with_least_defaults(selection, problem_data):
    # Start with an empty result
    result = pd.Series(data=EMPTY, index=selection)

    # A combination of default (empty) columns can only match rows in problem_data
    # that are empty in exactly those columns, since the remaining columns are matched
    # against the (non-empty) selection values. Only combinations present as such
    # empty-patterns in problem_data therefore need to be evaluated. If the selection
    # itself contains empty values this does not hold, and all combinations are evaluated.
    if isinstance(selection, pd.MultiIndex):
        selection_has_empty = any((c == -1).any() for c in selection.codes)
    else:
        selection_has_empty = bool(pd.isna(selection).any())

    if selection_has_empty:
        patterns = None
    else:
        pd_index = problem_data.index
        if isinstance(pd_index, pd.MultiIndex):
            empty_mask = np.column_stack([c == -1 for c in pd_index.codes])
        else:
            empty_mask = np.asarray(pd.isna(pd_index)).reshape(-1, 1)
        patterns = {tuple(r) for r in np.unique(empty_mask, axis=0)}

    # Fill in the blanks by successively using k = 0, ..., n default values,
    # where n is the number of index columns in the full problem..
    for k in range(len(selection.names) + 1):
        is_null = result.isnull()
        if not is_null.any():
            # Nothing left to fill
            break
        index_remainder = result[is_null].index
        result = result.fillna(
            _select_allowing_any_k_defaults(problem_data, index_remainder, k, patterns)
        )

    return result

def _get_parameter_values(data, selection, parameter, problem_data_cache=None):
    '''If a dict is supplied as problem_data_cache, data subsets for parameter/filter
    combinations are stored and reused. The dict must be emptied if data changes.'''

    if selection is not None:
        selection = selection.copy()
        # Drop filters not in data
        data_names = [n for n in data.index.names if n != 'parameter']
        for lvl in set(selection.names)-set(data_names):
            if (selection.nlevels > 1):
                selection = selection.droplevel(lvl)
            else:
                selection = None

    # If no filters supplied check if only one value can be returned
    # else return NaN
    if selection is None:
        result = data.xs(parameter, level="parameter")
        # Get rows with only NaNs in filter columns
        result = result.loc[result.index.to_frame().isna().all(axis=1)]
        if len(result) == 1:
            return result.values
        else:
            return np.array(EMPTY)

    # Get the data subset for the parameter in question,
    # and use the default for each dimension not specified in the selection.
    if problem_data_cache is not None:
        key = (parameter, tuple(selection.names))
        if key in problem_data_cache:
            problem_data = problem_data_cache[key]
        else:
            problem_data = _get_problem_data(data, selection.names, parameter)
            problem_data_cache[key] = problem_data
    else:
        problem_data = _get_problem_data(data, selection.names, parameter)
    if problem_data is None:
        return np.array([EMPTY]*len(selection))

    # Drop filters not in data
    for lvl in set(selection.names)-set(problem_data.index.names):
        selection = selection.droplevel(lvl)

    assert problem_data.index.names == selection.names

    # Get unique selections to imporve performance
    selection_unique = selection.unique()

    result = _select_with_least_defaults(selection_unique, problem_data).reindex(selection)

    return result.values

def _diff_parameter_data(s1, s2):
    '''Compare two pandas.Series of parameter values (as stored in ParameterRetriever.data,
    i.e. with a MultiIndex of filter columns and 'parameter', and float values) and return
    a pandas.DataFrame with the rows that differ between them.

    The two series are allowed to have different index levels (e.g. if 's2' has additional
    filter columns not present in 's1', or rows not present in 's1' and vice versa). Levels
    shared between the two are used to align them; any level only present in one of the two
    is included as-is (with NaN for rows coming only from the other series).

    Returns
    -------
    pandas.DataFrame
        Index of filter/parameter columns (union of levels in 's1' and 's2') and columns
        'scn1' and 'scn2' with the corresponding values. Only rows that differ (including
        rows only present in one of the two series) are included.'''

    df1 = s1.rename('scn1').reset_index()
    df2 = s2.rename('scn2').reset_index()

    cols1 = [c for c in df1.columns if c != 'scn1']
    cols2 = [c for c in df2.columns if c != 'scn2']
    common_cols = [c for c in cols1 if c in cols2]

    merged = pd.merge(df1, df2, how='outer', on=common_cols)

    index_cols = [c for c in merged.columns if c not in ('scn1', 'scn2')]
    merged = merged.set_index(index_cols).sort_index()

    # Rows are unchanged if values are identical, or both are missing/NaN
    unchanged = (merged['scn1'] == merged['scn2']) | (merged['scn1'].isna() & merged['scn2'].isna())

    return merged.loc[~unchanged]

def _get_filter_levels_and_values(prs):
    '''Get dict of all filter levels (keys) and available values (values) in data
    from iterable of ParameterRetriever objects'''
    filer_levels_values = {}
    for pr in prs:
        lvls = [lvl.replace('f_','') for lvl in pr.data.index.names if 'f_' in lvl]
        for lvl in lvls:
            filer_levels_values.update({lvl : filer_levels_values.get(lvl, set()) | set(pr.get_unique(lvl))})
    return filer_levels_values
