import numpy as np, os, sys

# Paths
emb_path = r'C:\Users\DHANUSH\Documents\EchoFlowQ_claude\results\embeddings\kannada10_embeddings.npz'
out_path = r'C:\Users\DHANUSH\.gemini\antigravity\brain\041815be-9ef2-414a-b731-98c366f76953\full_192_components.npz'

# Load embeddings (assumes a single array inside the .npz)
with np.load(emb_path) as data:
    key = data.files[0]
    X = data[key]
    print(f'Loaded embeddings {key} with shape {X.shape}')

# Import PCA implementation from the project
sys.path.append(r'C:\Users\DHANUSH\Documents\EchoFlowQ_claude')
from src.features.pca import EigenPCA

# Fit PCA to obtain 192 components
pca = EigenPCA().fit(X)
print('PCA fitted: eigenvectors shape', pca.eigenvectors_.shape)

# Save eigenvectors and eigenvalues
np.savez(out_path, eigenvectors=pca.eigenvectors_, eigenvalues=pca.eigenvalues_)
print('Saved full 192 components to', out_path)
