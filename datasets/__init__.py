from .rsvg_opt import build as build_rsvg_opt
from .rsvg_dior import build as build_dior_rsvg


def build_dataset(dataset_file: str, image_set: str, args):
    if dataset_file == 'rsvg_opt':
        return build_rsvg_opt(image_set, args)
    if dataset_file == 'dior_rsvg':
        return build_dior_rsvg(image_set, args)

    raise ValueError(f'dataset {dataset_file} not supported')


def get_make_tta_transforms(dataset_file: str):
    """Return the TTA transform factory for the given RSVG dataset."""
    if dataset_file == 'dior_rsvg':
        from .rsvg_dior import make_tta_transforms
    elif dataset_file == 'rsvg_opt':
        from .rsvg_opt import make_tta_transforms
    else:
        raise ValueError(f'dataset {dataset_file} does not support TTA transforms')
    return make_tta_transforms
