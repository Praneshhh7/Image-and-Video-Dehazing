# Video Dehazing using Dark Channel Prior (DCP)

This project comprehensively explores and implements video dehazing algorithms based on the **Dark Channel Prior (DCP)** method. It is designed to process noisy, hazy, fog-covered, or underwater footage frame-by-frame—substantially improving visibility, contrast, and color fidelity.

The repository includes multiple experimental implementations and variations of the DCP algorithm, including refinements like Guided Filtering to prevent halo artifacts.

---

## 📁 Repository Structure & Analysis

The folder comprises several distinct implementations of the same fundamental algorithm, structured to serve different experimentation needs (e.g., fast execution, high accuracy, and interactive visualization).

### 1. `cap.py` (Fast, Base Implementation)
This script provides a foundational, mathematical, NumPy-vectorized implementation of DCP. 
* **Key Difference:** It does **not** rely on a Guided Filter for transmission refinement, providing a faster but conceptually simpler baseline. 
* **Mechanism:** It uses simple Morphological Erosion alongside `numpy.amin()` to extract the rough Dark Channel and transmission maps directly, prioritizing processing speed over edge-artifact correction.

### 2. `dcp.py` (Refined Implementation with Evaluation)
This is an advanced variation that incorporates **Guided Filter** capabilities.
* **Key Difference:** Employs a Guided Filter in the `TransmissionRefine` method to greatly improve the transmission map along sharp edges or depth-discontinuities.
* **Evaluation Feature:** Specifically engineered for debugging and result analysis. During video execution, it specifically captures and saves side-by-side snapshot images of frame `1`, `5`, and `10` to the root folder (e.g., `input_frame_5.jpg` and `output_frame_5.jpg`).

### 3. `dcp_video.py` (Streamlined Video Pipeline)
Similar in core logic to `dcp.py` (including the Guided Filter transmission refinement), but stripped of the debugging frame-saves to serve as a pure video-to-video pipeline.
* **Key Difference:** Downscales the visual preview windows dynamically (`fx=0.6`, `fy=0.6`) to improve local playback performance on high-resolution videos, all while seamlessly rendering the output to an `.mp4` container. Also includes experimental (but commented out) bilateral filtering strategies.

### 4. `IVP.ipynb` (Interactive Notebook)
A Jupyter Notebook identical in implementation to `dcp_video.py`. 
* **Purpose:** Built for sequential, interactive testing and live tweaking of parameters (like kernel sizes or atmospheric percentages), providing a more robust visual-coding environment.

---

## ⚙️ How the Algorithm Works

1. **Dark Channel Computation:** In almost all non-sky patches, at least one color channel has very low intensity (close to zero). The dark channel isolates these regions to estimate initial haze concentration.
2. **Atmospheric Light (A) Estimation:** It isolates the top 0.1% brightest pixels from the dark channel (most haze-opaque) and samples their colors in the original image.
3. **Transmission Map (t) Estimation:** Measures how much light avoids scattering in the haze. The algorithm calculates initial raw transmission mathematically based on the atmospheric light estimation.
4. **Transmission Refinement (Guided Filter):** *(Applicable in `dcp.py` & `dcp_video.py`)* The raw transmission map often causes "halo" shapes around overlapping objects. The guided filter solves this using the original grayscale image to map distinct object edges correctly to the transmission layout.
5. **Image Recovery & Recomposition:** Reconstructs the haze-free frame utilizing an inverted transmission formula and clamps outputs properly into visual bounds.

---

## 🚀 Usage Guide

### Prerequisites
You need Python 3 installed alongside `opencv-python` and `numpy`:
```bash
pip install opencv-python numpy
```

### Running the Scripts

1. Place your target hazy video file (e.g., `Barracuda.mp4`) into the project directory.
2. Edit the bottom `__main__` block of whichever script you choose (`dcp_video.py` recommended for final renders) and update the input/output target paths:
   ```python
   if __name__ == '__main__':
       Video("Barracuda.mp4", "dehazed_output.mp4")
   ```
3. Execute the target script:
   ```bash
   python dcp_video.py
   ```
   *(Or run the block cell directly in `IVP.ipynb`)*

During processing, you will see a real-time playback render of both the original input frame and the recovering dehazed output parallelly. Press `q` anytime to safely interrupt the render.

## Acknowledgements
The foundational logic for the Dark Channel Prior methodologies implemented across these files derives from the 2009 cornerstone paper:
> **Single Image Haze Removal Using Dark Channel Prior**  
> *Kaiming He, Jian Sun, and Xiaoou Tang*
