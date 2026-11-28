<div align="center">

# CISRMamba

### Cross-Modal Interaction and Scan-Routing Mamba for Multi-Sensor Flood Inundation Mapping

</div>

## 🔎 Overview

CISRMamba addresses two recurring challenges in optical--SAR fusion: spatially varying
cross-modal reliability and the difficulty of tracing irregular flood boundaries with fixed
scan patterns. The network combines four components:

- **Deformable Scan Router (DSR):** adapts state-space scan trajectories to irregular flood contours.
- **Feature Complementary Module (FCM):** routes local responses through enhancement, complementation, or discrepancy suppression.
- **Refined Feature Integration (RFI):** combines spatial gating, channel recalibration, and a cross-modal difference residual.
- **Spectral Refinement Block (SRB):** restores high-frequency boundary details with wavelet-domain refinement.

The name **CISR** summarizes the central design:

| Initial | Principle | Implementation |
|:--:|:--|:--|
| 🔀 **C** | Cross-modal | FCM performs region-dependent routing between optical and SAR features. |
| 🔗 **I** | Interaction | RFI preserves complementary information while limiting modality dominance. |
| 🌀 **S** | Scan | SS4D provides four-directional state-space context modeling. |
| 🧭 **R** | Routing | DSR learns spatial offsets that steer the scan toward irregular structures. |

## 🧩 Architecture

<p align="center">
  <img src="figures/cisrmamba_architecture.png" width="100%" alt="Overall architecture of CISRMamba">
</p>

The optical and SAR streams use structurally identical but independently parameterized
four-stage encoders. DSR precedes the state-space scan at each scale; FCM and RFI then
perform region-dependent cross-modal fusion. A progressive decoder and the final SRB
produce the binary flood map.

### Key components

| Component | Role |
|:--|:--|
| `VSSEncoder` | Four-scale optical and SAR feature extraction. |
| `DeformableScanRouter` | Content-adaptive feature warping before state-space scanning. |
| `FCM` | Enhancement, complementation, and discrepancy-suppression routing. |
| `RFI` | Spatial and channel recalibration with a difference-guided residual. |
| `SRB` / `SFE` | Wavelet- and frequency-domain boundary refinement. |
| `AlignDecoderBlock` | Progressive alignment and decoding of multi-scale features. |

## 📊 Results

### Quantitative comparison

The following results are reported in the paper. All values are percentages.

| Dataset | mIoU | Accuracy | F1 | Precision | Recall |
|:--|--:|--:|--:|--:|--:|
| CAU-Flood | **91.53** | **97.81** | **95.47** | **95.23** | **95.73** |
| Wuhan | **58.67** | **87.67** | **70.65** | **72.89** | **68.56** |

On CAU-Flood, CISRMamba also obtains **86.03% Water IoU**. The complete model contains
**53.51 M parameters** and requires **13.95 GMACs** for a 256 x 256 input pair.

### Qualitative comparison on CAU-Flood

<p align="center">
  <img src="figures/cau_flood_qualitative_results.png" width="82%" alt="Qualitative comparison on the CAU-Flood dataset">
</p>

The red boxes highlight narrow channels, isolated water bodies, and regions with strong
background interference. White and black denote true positives and true negatives;
blue and magenta denote false positives and false negatives, respectively.

### Component ablation on CAU-Flood

<p align="center">
  <img src="figures/cau_flood_ablation.png" width="100%" alt="Qualitative component ablation on the CAU-Flood dataset">
</p>

Each row shows the optical image, SAR image, ground truth, four single-component-removal
variants, and the complete model. Differences are concentrated around narrow channels,
curved water--land boundaries, and isolated flood patches.

## Acknowledgements

This implementation builds on MobileMamba and `segmentation-models-pytorch`. We thank
the authors of the associated open-source projects and datasets.
