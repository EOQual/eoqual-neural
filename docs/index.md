# eoqual-neural

Réseaux de neurones de restauration d'images, rangés par rôle plutôt que par tâche : débruiteurs appris (DRUNet, GS-DRUNet, SwinIR, Restormer, via DeepInverse) utilisables seuls ou comme a priori d'un Plug-and-Play, réseau déplié USRNet (PSF et bruit en entrée) et son ajustement fin ; registre des poids pré-entraînés (empreinte, licence), outils de validation d'une restauration non linéaire (transfert par bande de fréquence, biais sur aplats) — appelé par eoqual-denoising et eoqual-deconvolution, seul module EOQual qui dépend de PyTorch — **en cours de développement**.

- [Documents techniques](technique/index.md) : principe, mise en œuvre,
  validation et limites des méthodes.
- [Notes de version](changelog.md) : ce qui change d'une version à l'autre.
- [Référence de l'API](api/index) : générée à partir du code source.

```{toctree}
:hidden:
:maxdepth: 2

technique/index
changelog
api/index
```
