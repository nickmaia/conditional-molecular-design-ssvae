from rdkit import Chem
from rdkit.Chem import Draw
from IPython.display import display

smiles = input("Enter a SMILES string: ").strip()
mol = Chem.MolFromSmiles(smiles)

if mol is not None:
    display(Draw.MolToImage(mol, size=(300, 300)))
else:
    print("Invalid SMILES string!")