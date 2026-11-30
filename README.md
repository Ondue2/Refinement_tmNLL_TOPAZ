# Refinement_tmNLL_TOPAZ
A refinement program designed for neutron diffraction data obtained from TOPAZ at ORNL

This program can refine nuclear and magnetic structure for **k** = (0,0,0).

The program is written and tested in Python 3.13.

**Required packages**: `numpy`, `scipy.optimize`, `pandas`, `matplotlib.pyplot`, `sympy`, `pymatgen.symmetry.maggroups`

For the optimization method, this program supports global optimization using the differential evolution algorithm as well as local optimization using L-BFGS-B method. The recommend workflow is to refine the data with global optimization first and polish it with local optimization. 

This program uses twice the mean negative log-Gaussian likelihood (tmNLL) as the objective to minimize instead of the conventional Chi2 objective. Using the tmNLL objective might mitigate statistical bias that occurs when using the conventional Chi2 objective with a weighting scheme. 

This program uses the _SHELX_ weighting scheme with parameters _a_ and _b_. Since this program uses tmNLL as a objective instead of Chi2, it uses _P_ = _I<sub>c_ instead of _P_ = (2*I<sub>c</sub>* + _I<sub>o</sub>_)/3. The parameters _a_ and _b_ are to be optimized, to best model the uncertainty.

This program supports extinction correction based on the isotropic Becker-Coppens Type I Gaussian correction following _JANA_.

For details on the theoretical background of this program, please see [Theoretical background for Refinement_tmNLL_TOPAZ.pdf](https://github.com/Ondue2/Refinement_tmNLL_TOPAZ/blob/main/Theoretical%20background%20for%20Refinement_tmNLL_TOPAZ.pdf).

## Test with synthetic data and tutorial 

You can use [Refinement_tmNLL_TOPAZ.ipynb](https://github.com/Ondue2/Refinement_tmNLL_TOPAZ/blob/main/Refinement_tmNLL_TOPAZ.ipynb) to implement the refinement code. In the notebook, there is a preset for refining synthetic data [Test data/Cr2O3_synthetic.hkl](https://github.com/Ondue2/Refinement_tmNLL_TOPAZ/blob/main/Test%20data/Cr2O3_synthetic.hkl) that you can use for the tutorial. 

The synthetic data is made by adopting the structural and magnetic parameters of Cr<sub>2</sub>O<sub>3</sub> reported at [B J Brown _et al._, _J. Phys: Condens. Matter_ **14**, 1957 (2002)](https://iopscience.iop.org/article/10.1088/0953-8984/14/8/323). The ADP parameters are given arbitrarily (see the next subsection). To see whether the code captures the real uncertainty of the data when the reported uncertainty is unreliable, we fixed the reported sigma values to unity but added Gaussian noise whose variance is given by 1 + (_aI<sub>c</sub>_)<sup>2</sup> + scale\**bI<sub>c</sub>* and used _a_ = 0.02, _b_ = 0.002, and scale = 0.02\*max(*I<sub>c</sub>*). 

### Initialization

<img width="1215" height="698" alt="image" src="https://github.com/user-attachments/assets/e3962aa4-7257-42fa-b013-d3631a342bac" />

In the first cell, you should enter the initial parameters for refinement. Here, the values of Cr<sub>2</sub>O<sub>3</sub> were entered, and these values were also used to synthesize the data. If you disable refinement for some parameters, the values will be fixed at these initial values. These values are also used to estimate the rough scale of the data in the refinement program, so the parameters should not differ wildly from the true parameters. Recommendation is to use the values obtained from X-ray diffraction measurements.

### Import data

<img width="266" height="92" alt="image" src="https://github.com/user-attachments/assets/ba2c4e75-e3b0-4bcf-8093-261d4a5fd8a1" />

You are supposed to import data in the second cell. It will print out the number of peaks in the data.

### Initialize refinement

<img width="745" height="352" alt="image" src="https://github.com/user-attachments/assets/d1cbdc3f-6960-4bdd-ab8a-5d3c37ee3cb4" />

In the third cell, you are supposed to give the magnetic space group (MSG) to test. If `print_freedoms` == **True**, it will print out "Active keys", "Free displacements", "Free U elements", and "Free magnetic moments". There are six types of possible "Active keys". 

1. **magnetic moment**: {atom}\_m\_{i}
2. **occupancy**: {atom}\_occ
3. **displacement (displacement from the initial position)**: {atom}\_posit\_{i}
4. **ADP parameter**: {atom}\_U\_{i}
5. **extinction parameter**: 'g'
6. **weighting parameters**: 'a', 'b' 

For the magnetic moments, displacement, and ADP parameters, the parameters to be refined are the vector coefficients. The vectors will also be printed out if `print_freedoms` == **True**.

**Vector for magnetic moment**: \[ma, mb, mc\] in units of the Bohr magneton. <br>
**Vector for displacement**: \[Δx, Δy, Δz\] in the fractional coordinates. <br>
**Vector for ADP parameter**: \[U11, U22, U33, U23, U13, U12\] in the unit of Å<sup>2</sub>.

Each key has a default value and bounds for optimization.

**Default values and bounds for active keys**

|Key|Default value|Defalut bounds|
|:-----:|:------:|:------:|
|m| Input value | \[-10, 10\] |
|occ| Input value | \[0, 1\] |
|posit| 0 | \[-0.05, 0.05\] |
|U| 0 | \[-0.1, 0.1\] |
|g| 0 | \[0, 0.1\] |
|a| 0 | \[0, 0.2\] |
|b| 0 | \[0, 0.1\] |

You can also apply constraints by using the argument `constraints`, and feeding a list of `constraints` = \["constraint1", "constraint2", ..\] to `refinement.init_refinement`. There are five types of constraints.

1. **"UEqual_{atom1}_{atom2}"**: Make the ADP parameters of atom1 and atom2 equal. Only refine the ADP parameters of atom1 and disable those of atom2.
2. **"positEqual_{atom1}_{atom2}"**: Make the atomic positions of atom1 and atom2 equal (the initial values of atomic positions for atom1 and atom2 should be equal). Only refine the atomic coordinates of atom1 and disable refinement for those of atom2.
3. **"occSum_{atom1}\_{atom2}\_{n}"**: Make the sum of occupation of atom1 and atom2 eqaul to the number n. Only refine the occupation of atom1 and disable refinement for that of atom2.
4. **"exclude_{atom}"**: Exclude the atom from the refinement. Make the signal from the atom zero regardless of the initial input. Disable refinement for all related parameters.
5. **"positFix_{all or atom}"**: If all, atomic positions of all atoms are fixed to the initial input. If {atom}, the atomic position of the atom is fixed to the initial input. Disable refinement for all related parameters.

### Conduct refinement

<img width="542" height="409" alt="image" src="https://github.com/user-attachments/assets/73d0a90d-2db0-4c7e-b1b2-0ccae2c852a3" />

In the fourth cell, you can conduct refinement and see the results. Before conducting refinement, you can set 'refinement.atol', which is the absolute tolerance for convergence of differential evolution. The default is 'refinement.atol' = 0.01. Typically, refinement takes a few minutes and performs well with 'refinement.atol' = 0.1. 'refinement.atol' = 0.01 takes several tens of minutes but yields excellent optimization performance. You can disable or enable keys with `refinement.set_params[key]`. You can set the initial value and bounds of keys using `refinement.params[key]` and `refinement.bounds[key]`, respectively.

You can implement differential evolution with `refinement.conduct_differential_evolution()` and minimize with `refinement.conduct_minimize_ls()`.

### Get results

Using `refinement.process_results`, you can print out, return, and save the results. The results compose of six DataFrames.

1. **symmetry_lattice_information**: This DataFrame contains lattice constans, lattice angles, and magnetic space group. <br><br>
<img width="368" height="38" alt="image" src="https://github.com/user-attachments/assets/e11bf5a4-7a60-47c1-94a0-70b4843c8deb" /> <br>

2. **fitting_information**: This DataFrame contains metrics about fitting quality, such as wGOF, R, wR2, tmNLL, and weighting parameters _a_ and _b_. R is calcuated only using the positive _I<sub>o</sub>_. <br><br>
<img width="378" height="41" alt="image" src="https://github.com/user-attachments/assets/695ef6c6-1f3f-4949-8ad7-861dab395608" /> <br>
It is impressieve that the refinement almost correctly captured the synthetic weighting parameters (_a_ = 0.02, _b_ = 0.002).

3. **magnetic_information**: This DataFrame contains refined magnetic moments. <br><br>
<img width="318" height="45" alt="image" src="https://github.com/user-attachments/assets/f6cd783c-14ce-4033-bdee-90746785621c" /> <br>

4. **structural_information**: This DataFrame contains refined structural parameters. U_egen is the eigenvalues of U matrices, which should be positive. <br><br>
<img width="639" height="234" alt="image" src="https://github.com/user-attachments/assets/df9e0ff1-0d30-4397-9144-53aa5c1dae1c" /> <br>

5. **scale_ect_information**: This DataFrame contains the (normalized) scale parameter and extinction parameter g. <br><br>
<img width="188" height="63" alt="image" src="https://github.com/user-attachments/assets/a6d41195-c501-49eb-947c-136c42a1d812" /> <br>

6. **fitting_params**: This DataFrame contains the values, error (calcauted from Jacobian with fixed weight), and activeness (True for refinement enable and False for refinement disable) of all keys. <br><br>
<img width="340" height="342" alt="image" src="https://github.com/user-attachments/assets/d9eb092b-7679-4adc-9499-ba7045b6a26f" /> <br>

Using the arguments of `print_out`, `return_out`, `save` of `refinement.process_results`, you can print out, return, and save these DataFrames. 

You can alo plot the fitting results using `refinement.plot_results` and save the plot as a figure using the argument `save`. In the plot, only hkl peaks whose *I<sub>c</sub>* are larger than 1e-6\*max(*I<sub>c</sub>*) are used. It generates two plots. The first one shows *I<sub>o</sub>* (the red bar) and *I<sub>c</sub>* (the blue bar) in the upper panel (logarithm y scale) and the corresponding weighted residual in the lower panel. <br><br>

<img width="1244" height="631" alt="image" src="https://github.com/user-attachments/assets/623c420c-e5d8-401d-b1d1-13aeb4c3c0e8" /> <br>

The second plot shows the reduced Chi2 for each bin with different intensity range (the blue bar) and the reduced Chi2 for all data (the dashed blue line). The annotation N = number displays how many peaks are in the intensity range. <br><br>

<img width="1232" height="437" alt="image" src="https://github.com/user-attachments/assets/f1e160fe-c6e5-4f3c-81a5-f674773d23ae" />




