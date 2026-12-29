import os

#os.environ["JAX_PLATFORMS"] = "cpu"

import jax
import jax.numpy as jnp

print(jax.devices())

#x = jnp.ones((1000, 1000))

#print(x.device)
#print(x.device.platform)



import matplotlib.pyplot as plt 
import numpy as np
import jax.numpy as jnp 
import pickle 
import pandas as pd 
from jax import random,vmap
import yaml  
from pathlib import Path
from tqdm.auto import tqdm
import pickle


#from sheap.Utils.Constants import DEFAULT_LIMITS,DEFAULT_BOL_CORRECTIONS,DEFAULT_SINGLE_EPOCH_ESTIMATORS
from sheap import Sheapectral
# from sheap.Utils.SpectralReaders import parallel_reader 
# from sheap.SheaProducts.SheapExtract import sheaposterior_as_table


from SheapModelConverter import SheapModelConverter

def get_sheap_fit(sheap, index=0):

    result = sheap.result

    # Prefer the actual spectrum used during fitting
    spectra = getattr(
        getattr(sheap, "fitting_class", None),
        "spec", None,
    )

    if spectra is None:
        spectra = sheap.spectra

    w, f, e = np.asarray(spectra[index], dtype=float)

    params = result.params[index]
    scale = float(result.scale[index])

    # Evaluate native SHEAP model
    model = np.asarray(
        sheap.spectral_model(jnp.asarray(w), params)
    )

    # Normalize flux, uncertainty and model
    f = f / scale
    e = e / scale
    model = model / scale

    # SHEAP mask convention: True = bad pixel
    m = ~np.asarray(result.mask[index], dtype=bool)

    m &= (
        np.isfinite(w)
        & np.isfinite(f)
        & np.isfinite(e)
        & np.isfinite(model)
        & (e > 0)
    )

    elapsed_time = result.elapsed_time

    # Only report this as individual runtime for single-spectrum fits
    seconds = None

    if len(result.params) == 1 and np.isscalar(elapsed_time):
        if isinstance(elapsed_time, (int, float, np.number)):
            seconds = float(elapsed_time)

    return {
        "wave": w,
        "flux": f,
        "error": e,
        "model": model,
        "goodpixels": m,
        "seconds": seconds,
        "elapsed_time": elapsed_time,
        "chi2_red": float(result.chi2_red[index]),
    }


name_files = "bernal_spectras"
files_path = "../../extra_files_results_paper_SHEAP/"
with open(files_path +f"{name_files}.pkl", "rb") as f:
    dict_spectra = pickle.load(f)
base_panda = pd.read_csv(files_path +f"{name_files}.csv")


names = list(dict_spectra.keys())
spectra = np.stack([i["new"] for i in dict_spectra.values()])
z = np.stack([i["z"] for i in dict_spectra.values()])
coords = np.stack([i["coords"] for i in dict_spectra.values()])

sheapspectral = Sheapectral(spectra,z=z,coords=coords,names=names,wavelength_correction="pending")


add_host = {"z_include":None,"age_include":None}
sheapspectral.makemodel((3800,8000),n_broad=2,n_narrow=1,group_method= True ,fe_mode ="template",continuum_profile="powerlaw",
                          add_winds=False,add_outflow=False,
                           add_uncommon_narrow=False,add_host = add_host,add_balmer_continuum=True,verbose=True)#,broad_mode="element"


sheapspectral.fitmodel(list_num_steps=[2000],list_learning_rate=[1e-2],run_fit=True)


converter = SheapModelConverter.from_sheap(
    sheapspectral,
    stage="step1",
    ignore_unsupported=True,
)

output_dir = Path("benchmark_results") / name_files

methods = ["SHEAP", "PyQSOFit", "pPXF"]

for method in methods:
    (output_dir / method).mkdir(parents=True, exist_ok=True)

failures = []

for index, name in enumerate(tqdm(names, desc="Fitting spectra")):

    filename = f"{index:06d}.pkl"

    data = None

    for method in methods:

        output_path = output_dir / method / filename

        # Skip previously saved solutions
        if output_path.is_file():
            continue

        #try:

        if method == "SHEAP":

            result = get_sheap_fit(
                sheapspectral,
                index=index,
            )

        else:

            # Prepare the common wavelength grid only once
            if data is None:
                data = converter.get_ppxf_spectrum(
                    index=index
                )

            if method == "PyQSOFit":

                result = converter.fit_pyqsofit_native(
                    **data,
                    allow_model_difference=True,
                    strict=False,
                )

            elif method == "pPXF":

                result = converter.fit_ppxf(
                    **data,
                    full_model=True,
                    allow_weight_approximation=True,
                )

        # Add identification information
        result["name"] = name
        result["index"] = index
        result["code"] = method

        # Save the complete solution
        # Use a temporary file to avoid incomplete pickles
        tmp_path = output_path.with_suffix(".tmp")

        with open(tmp_path, "wb") as file:
            pickle.dump(
                result,
                file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )

        tmp_path.replace(output_path)

        # except Exception as exc:

        #     failures.append({
        #         "index": index,
        #         "name": name,
        #         "code": method,
        #         "error": str(exc),
        #     })

           # tqdm.write(f"{name} | {method}: {exc}")

# Save failed cases
# pd.DataFrame(
#     failures,
#     columns=["index", "name", "code", "error"],
# ).to_csv(output_dir / "failures.csv", index=False)


# index= 1

# data = converter.get_ppxf_spectrum(index=index)

# results = {
#     "PyQSOFit": converter.fit_pyqsofit_native(
#         **data,
#         allow_model_difference=True,
#         strict=False,
#     #    npca_gal=5,
#     ),
#     "pPXF": converter.fit_ppxf(
#         **data,
#         full_model=True,
#         allow_weight_approximation=True,
#     ),
# }
# results["SHEAP"] = get_sheap_fit(sheapspectral, index=index)