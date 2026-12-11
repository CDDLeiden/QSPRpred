from typing import Callable

from rdkit import Chem
from rdkit.Chem import AllChem, Draw

from qsprpred.data.storage.interfaces.chem_store import ChemStore
from qsprpred.logs import logger

standard_grid = Draw.MolsToGridImage


def interactive_grid(mols, *args, molsPerRow=5, **kwargs):
    """
    install mols2grid with pip to use
    """

    import mols2grid

    return mols2grid.display(mols, *args, n_cols=molsPerRow, **kwargs)


def smiles_to_grid(
    smiles,
    *args,
    mols_per_row=5,
    impl: Callable = standard_grid,
    max_mols: int | None = 100,
    **kwargs,
):
    """Draw molecules given as SMILES in a grid.

    Args:
        smiles: SMILES of the molecules to draw
        mols_per_row (int): number of molecules per row
        impl (Callable): function that draws the grid
        max_mols (int | None):
            maximum number of molecules to draw; the default grid fails to render
            images with more than about 800 molecules, `None` draws all of them;
            ignored for `interactive_grid`
        args: additional positional arguments to pass to `impl`
        kwargs: additional keyword arguments to pass to `impl`
    """
    mols = []
    for smile in smiles:
        try:
            m = Chem.MolFromSmiles(smile)
            if m:
                AllChem.Compute2DCoords(m)
                mols.append(m)
            else:
                raise Exception(f"Molecule empty for SMILES: {smile}")
        except Exception:
            pass

    # mols2grid pages its output, so it can show any number of molecules
    if impl is not interactive_grid and max_mols is not None and len(mols) > max_mols:
        logger.warning(
            f"Drawing only the first {max_mols} of {len(mols)} molecules, "
            "set `max_mols` to draw more."
        )
        mols = mols[:max_mols]
    return impl(mols, *args, molsPerRow=mols_per_row, **kwargs)


def table_to_grid(
    table: ChemStore,
    mols_per_row: int = 5,
    impl: Callable = standard_grid,
    *args,
    max_mols: int | None = 100,
    **kwargs,
):
    """Draw the molecules of a table in a grid.

    Args:
        table (ChemStore): table with the molecules to draw
        mols_per_row (int): number of molecules per row
        impl (Callable): function that draws the grid
        max_mols (int | None):
            maximum number of molecules to draw, `None` draws all of them
        args: additional positional arguments to pass to `impl`
        kwargs: additional keyword arguments to pass to `impl`
    """
    return smiles_to_grid(
        table.smiles,
        *args,
        mols_per_row=mols_per_row,
        impl=impl,
        max_mols=max_mols,
        **kwargs,
    )
