# Refinement_tmNLL_TOPAZ
Refinement program designed for neutron diffraction data obtained from TOPAZ at ORNL

This program can refine nuclear and magnetic structure for **k** = (0,0,0).

The program is written and tested in Python 3.13.

**Required packages**: `numpy`, `scipy.optimize`, `pandas`, `matplotlib.pyplot`, `sympy`, `pymatgen.symmetry.maggroups`

For the optimization method, this program supports global optimization using the differential evolution algorithm as well as local optimization using L-BFGS-B method. This code is designed to use global optimization first and polish with local optimization. 

This program uses twice the mean negative log-Gaussian likelihood (tmNLL) as the objective to minimize instead of the conventional Chi2 objective. Using the tmNLL objective might mitigate statistical bias that occurs when using the conventional Chi2 objective with a weighting scheme. 

This program uses the _SHELX_ weighting scheme with parameters _a_ and _b_ with _P_ = _I<sub>c</sub>_. Using _P_ = _I<sub>c_ instead of _P_ = (2*I<sub>c</sub>* + _I<sub>o</sub>_)/3 minimizes the statistical bias when the objective is tmNLL instead of Chi2. The parameters _a_ and _b_ are to be optimized, rather than fixed, and their effect flattens Chi2 when the objective is tmNLL.

This program supports extinction correction based on the isotropic Becker-Coppens Type I Gaussian correction following _JANA_.

For details on the theoretical background of this program, please see [Theoretical background for Refinement_tmNLL_TOPAZ.pdf](https://github.com/Ondue2/Refinement_tmNLL_TOPAZ/blob/main/Theoretical%20background%20for%20Refinement_tmNLL_TOPAZ.pdf).

## Test with synthetic data and tutorial 

You can use [Refinement_tmNLL_TOPAZ.ipynb](https://github.com/Ondue2/Refinement_tmNLL_TOPAZ/blob/main/Refinement_tmNLL_TOPAZ.ipynb) to implement the refinement code. In the notebook, there is a preset for refining synthetic data [Test data/Cr2O3_synthetic.hkl](https://github.com/Ondue2/Refinement_tmNLL_TOPAZ/blob/main/Test%20data/Cr2O3_synthetic.hkl) that you can use for the tutorial. 

The synthetic data is made by adopting the structural and magnetic parameters of Cr<sub>2</sub>O<sub>3</sub> reported at [B J Brown _et al._, _J. Phys: Condens. Matter_ **14**, 1957 (2002)](https://iopscience.iop.org/article/10.1088/0953-8984/14/8/323). The ADP parameters are given arbitrarily (see the next subsection). To see whether the code captures the real uncertainty of the data beyond the reported uncertainty, we fixed the reported sigma values to unity but added Gaussian noise whose variance is given by 1 + (_aI<sub>c</sub>_)<sup>2</sup> + scale\**bI<sub>c</sub>* and used _a_ = 0.02, _b_ = 0.002, and scale = 0.02\*max(*I<sub>c</sub>*). 

### Initialization

<img width="893" height="555" alt="image" src="https://github.com/user-attachments/assets/0c7604e3-044d-4b6a-8280-0768d6d96d30" />

In the first cell, you should enter the initial parameters for refinement. Here, the values of Cr<sub>2</sub>O<sub>3</sub> were entered, and these values were also used to synthesize the data. If you disable refinement for some parameters, the values will be fixed at these initial values. These values are also used to estimate the rough scale of the data in the refinement program, so the parameters should not differ wildly from the true parameters. I recommend using the values obtained from X-ray diffraction measurements.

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

1. **symmetry_lattice_information**: This DataFrame contains lattice constans, lattice angles, and magnetic space group.
<img width="368" height="38" alt="image" src="https://github.com/user-attachments/assets/e11bf5a4-7a60-47c1-94a0-70b4843c8deb" />

2. **fitting_information**:
