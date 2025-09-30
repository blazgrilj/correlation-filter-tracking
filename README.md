# Exercise 3: Correlation Filter Tracking

Author: Blaž Grilj

## Introduction

This exercise implements a simplified **MOSSE correlation filter tracker** [1] for visual object tracking. The tracker was evaluated on the **VOT2014 dataset** [3] using the **Tracking Toolkit (lite)** [2].

---

## Experiments

* **Baseline performance:** Average overlap 0.476, 51 failures, ~956 FPS.
* **Update rate (α):** Best results at 0.1; too low → slow adaptation, too high → overfitting.
* **Gaussian parameter (σ):** Best performance with σ = 2–5.
* **Template size:** 1.5× improves robustness but lowers FPS.

---

## Conclusion

The MOSSE tracker performs **fast and robust tracking**, with parameters α = 0.1, σ = 2–5, and 1.5× template size offering the best balance between adaptability and speed.

---

## References

[1] D. S. Bolme et al., “Visual object tracking using adaptive correlation filters,” *CVPR*, 2010.
[2] A. Lukezic, “pytracking-toolkit-lite,” [https://github.com/alanlukezic/pytracking-toolkit-lite/tree/master](https://github.com/alanlukezic/pytracking-toolkit-lite/tree/master).
[3] VOT, “Visual object tracking 2014,” [http://box.vicos.si/vot/vot2014.zip](http://box.vicos.si/vot/vot2014.zip).
