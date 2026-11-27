# Value Learning in Markov Decision Processes (Context dependency)

Our algorithm, SVSL-P, observes a certain MOMDP envirnment, a given set of value labels and demonstrations of preferences of a (here, simulated) society of diverse agents with different value systems (multiobjective preference weights). Then, it simultaneously learns a reward vector for the MOMDP that implements a value alignment specification for the given set of values, a set of  upto `L` preference weights that describe the different preferences observed, a clustering of agents into these value systems, and a weight-dependent policy \(\Pi(s,a|W)\) that approximates the optimal policy for any given set of weights (in particular those selected as the clusters of the society).

This branch now perfohas code for performing context dependent value system learning (on development).

The repository includes the other algorithms used in the paper in the evaluation, namely Envelope Q-learning from MORL-baselines [MORL baselines](https://mo-gymnasium.farama.org/examples/morl_baselines/), a modification of our previous algorithm [Value Learning From Preferences](https://github.com/andresh26-uam/ValueLearningFromPreferences/tree/ECAI_VSL), and a custom implementation of [Preference-based Multi-Objective Reinforcement Learning](https://arxiv.org/html/2507.14066v1).

This is a development branch. The version of the code accepted at AAMAS 2026 is available in the branch [AAMAS2026](https://github.com/andresh26-uam/ValueLearningInMOMDP/tree/AAMAS2026) and in the supplementary material of the OpenReview version.

## Installation from GitHub

## Python Environment
1. Select an empty main folder, go inside.
2. Create a virtual environment with Python 3.13+. We used 3.13.5 in the paper.
    - `python3.13 -m venv .venv`
    - `source .venv/bin/activate`
### If not changing the full code:
1. Clone the following repositories inside the main folder.
    - [MORL baselines fork](https://github.com/andresh26-uam/morl-baselines-reward.git).
    - [Mushroom RL fork](https://github.com/andresh26-uam/mushroom-rl-kz.git). Then make sure to select the branch "andres-dev".
        - `cd mushroom-rl-kz`
        - `git checkout andres-dev`
        - `cd ..`
2. Clone this repository in the main folder. 
    - `git clone https://github.com/andresh26-uam/ValueLearningInMOMDP.git`
    - `cd ValueLearningInMOMDP`
3. Install packages
    - `pip install ../mushroom-rl-kz`
    - `pip install ../morl-baselines-reward` 

4. Requirements.
    - `pip install -r full_requirements.txt`

### If planning on modifying the full code (or found issues):
1. Perform the steps 1-2 from "If not modifying the full code".
1. Clone the following repositories in folder F.
    - `cd ..` (if needed to get to F)
    - Clone: [Baraacuda](https://github.com/ARAAC/baraacuda.git). Then, make sure to select the branch "andres-dev":
        - `cd baraacuda`
        - `git checkout andres-dev`
        - `cd ..`
        If have no access to the repository, try downloading the ZIP. If not possible, please send email to andres.holgado@urjc.es and I will provide try to provide you with the source code.
    
    - Clone: [Imitation fork](https://github.com/andresh26-uam/imitationgym1.git)
    - Install Imitation (inside the virtual env): `python -m pip install -e imitationgym1/`
    - Install Baraacuda (inside the virtual env): `python -m pip install -e baraacuda/`

1. Might need to install pycddlib: `sudo apt update & sudo apt install -y libcdd-dev libgmp-dev`

1. Step 3 from "If not modifying the full code".

1. Requirements.
    - Remove or comment the lines that automatically clone the previous github repos in `full_requirements.txt` (might be 15 and 62).
    - `pip install -r full_requirements.txt`


## Installation of the static version in OpenReview

1. Go into ValueLearningInMOMDP.
2. Create a virtual environment with Python 3.13+. We used 3.13.5 in the paper.
    - `python3.13 -m venv .venv`
    - `source .venv/bin/activate`
    - `pip install -r full_requirements.txt`

## Reproduce experiments.
### Generate preference datasets (and execute the Envelope Q learning baseline)
- FF environment `sh script.sh -ffmo -genrt -algo pc -L 10 -expol envelope -pol envelope`
- MVC environment `sh script.sh -mvc -genrt -algo pc -L 10 -expol envelope -pol envelope`
### Training
The code is not memory efficient, you need at least 16GB RAM (preferably 32GB) and run only one of these simultaneously.
- SVSL-P, FF: `sh script.sh -ffmo -trval -algo cpbmorl -L 10 -prefix "repr" -pdata "" -seeds 25,26,27,28,29,30,31,32,33,34`
- PbMORL, FF: `sh script.sh -ffmo -trval -algo pbmorl -L 10 -prefix "repr" -pdata ""  -seeds 25,26,27,28,29,30,31,32,33,34`
- SVSL, FF: `sh script.sh -ffmo -trval -algo pc -L 10 -prefix "repr" -pdata ""  -seeds 25,26,27,28,29,30,31,32,33,34`
- SVSL-P, MVC: `sh script.sh -mvc -trval -algo cpbmorl -L 15 -prefix "repr" -pdata ""  -seeds 26,27,28,29,30,31,32,33,35`
- PbMORL, MVC: `sh script.sh -mvc -trval -algo pbmorl -L 15 -prefix "repr" -pdata "" -seeds 26,27,28,29,30,31,32,33,35`
- SVSL, MVC: `sh script.sh -mvc -trval -algo pc -L 15 -prefix "repr" -pdata "" -seeds 26,27,28,29,30,31,32,33,35`

- CTXVSL-P, FF: `sh script.sh -ffmo -trval -algo ctxpbmorl -L 10 -prefix "repr" -pdata "" -seeds 25,26,27,28,29`

The results can be accessed, e.g., for the first case, under folder `results/ffmo/experiments/repr_cpbmorl_ffmo_EnvelopeClusteredPBMORL_from_envelope`.