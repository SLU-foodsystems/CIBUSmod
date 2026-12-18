# `InputsMgmt`

InputsMgmt reads cached cumulative life cycle inventories (LCIs) from the
`ecoinvent` folder in the configured data directory. When files are missing,
it attempts to fetch them through `ecoinvent-interface`. CIBUSmod requires
version 3.1 of this package for the updated ecoQuery login flow.

Sign in to [ecoQuery](https://ecoquery.ecoinvent.org/) in a browser first and
accept any pending agreements. Your license must include access to the
requested release and system model.
In an interactive notebook or terminal, run the usual `InputsMgmt` cell or
script. If a download is needed, enter any missing credentials in the hidden
prompts.

For manual setup, select the matching release and system model in ecoQuery,
then download the **LCI** ecoSpold2 file from each dataset's **Export**
section. Save it as `data/ecoinvent/ecoinvent-<version>-<system_model>-lci-<id>.xml`,
using the dataset ID from the error message. A complete cache can be used
offline.

{{ docstring("CIBUSmod.mgmt_modules.inputs_mgmt.InputsMgmt", "CIBUSmod/mgmt_modules/inputs_mgmt.py") }}
