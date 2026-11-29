from .loadNWB import loadNWB, GLOBAL_STIM_NAMES, ALL_PROTOCOLS
from .loadABF import loadABF

def loadFile(file_path, return_obj=False, old=False, load_data=True, protocol=ALL_PROTOCOLS, scale_units=True):
    '''
    Loads ABF or NWB files, returns data in the same format (time in s, response in mV,
    command in pA for current clamp). Optionally returns the original object.

    protocol / scale_units only apply to NWB files, which can hold several protocols per file:
    protocol defaults to every sweep in the file (see loadNWB for the options) and scale_units
    converts the NWB SI units to mV / pA. An ABF file holds one protocol already in mV / pA,
    so both are ignored for ABF. old=True uses the legacy NWB 1 reader as-is.
    '''
    lower = str(file_path).lower()
    if lower.endswith('.abf'):
        return loadABF(file_path, return_obj=return_obj, load_data=load_data)
    elif lower.endswith('.nwb'):
        if old:
            return loadNWB(file_path, return_obj=return_obj, old=True, load_into_mem=load_data)
        return loadNWB(file_path, return_obj=return_obj, load_into_mem=load_data,
                       protocol=protocol, scale_units=scale_units)
    else:
        raise ValueError("Unsupported file type. Only .abf and .nwb files are supported.")


def list_protocols(file_path):
    '''
    Protocols recorded in a file, in recording order, read from the header / metadata only.
    An ABF file holds one protocol (empty list if it has no name); an NWB file can hold several.
    '''
    lower = str(file_path).lower()
    if lower.endswith('.abf'):
        import pyabf
        protocol = pyabf.ABF(file_path, loadData=False).protocol
        return [protocol] if protocol else []
    elif lower.endswith('.nwb'):
        from .loadNWB import nwbFile
        return list(nwbFile(file_path, load_into_mem=False, protocol=ALL_PROTOCOLS).protocols)
    else:
        raise ValueError("Unsupported file type. Only .abf and .nwb files are supported.")
