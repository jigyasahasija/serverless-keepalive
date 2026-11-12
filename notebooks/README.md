# Running the notebooks

The notebooks import the `keepalive` package from `src/` and read the trace data from `data/raw/` and `data/processed/`. They run the same way on a laptop and on PACE ICE; what changes is where the data and the Python environment live, and which machine runs the Python kernel.

`azure_eda.ipynb` and `huawei_eda.ipynb` each load one whole trace. On 4 cores, a full run of the Azure notebook peaks at about 12 GB of memory and takes about two minutes, and the Huawei notebook peaks at about 5 GB and takes under a minute.

## On your laptop

1. Install [uv](https://docs.astral.sh/uv/) if you don't have it: `curl -LsSf https://astral.sh/uv/install.sh | sh`.
2. From the repository root, build the environment:

       uv sync --frozen --python 3.12

   This creates `.venv/` from `uv.lock`, including the `dev` group with `ipykernel`, which VS Code needs to run a notebook. Without `--python 3.12`, uv may pick a newer Python than the one the lockfile was tested with.
3. Download the data, then clean it:

       uv run python scripts/download_data.py
       uv run python scripts/preprocess_data.py

   The first command writes the Azure trace to `data/raw/azure2019/` (about 400 MB of Parquet) and the Huawei trace to `data/raw/huawei2025/`. The second writes the cleaned tables the `keepalive` package loads to `data/processed/` (about 330 MB) in under a minute. Google Drive sometimes refuses the Huawei download with "quota exceeded"; the Azure files are already in place by then, and a later rerun finishes the Huawei part, which `huawei_eda.ipynb` needs.
4. Open the notebook in VS Code, choose "Select Kernel", then "Python Environments", then `.venv/bin/python`, and run it. Close other memory-hungry programs first if your laptop has 16 GB or less.

## On PACE ICE

### How ICE is laid out

ICE has two kinds of machines:

- A login node is what `ssh` lands on. Slurm limits each user there to 1 CPU core and 4 GiB of memory, however large the machine looks. It is fine for editing, git, and short scripts.
- A compute node is a machine Slurm lends you for a job. You get the cores and memory you ask for, for the time you ask for.

VS Code Remote-SSH starts its server, and therefore every notebook kernel, on the machine you connect to. If you connect to the login node, the kernel runs on the login node: light cells work, but `load_trace` on the Azure trace in `azure_eda.ipynb` goes past 4 GiB and the kernel is killed ("kernel died" or "kernel crashed"). To run a notebook properly, connect VS Code to a compute node (option A below) or run the notebook as a batch job (option B).

ICE also has two storage areas, and every node sees both:

- Home (`~`, 30 GB quota) keeps its files.
- Scratch (`~/scratch`, 300 GB quota) deletes files that nobody has read for about 60 days.

Keep the repository and `.venv` in home and only the data on scratch. Because both are mounted on every node, a compute node runs the same `.venv` and reads the same data as the login node; nothing is copied.

### One-time setup

Do these steps on the login node unless a step says otherwise.

1. Connect: `ssh <gt-username>@login-ice.pace.gatech.edu`. Off campus, connect to the GT VPN first.
2. Install uv: `curl -LsSf https://astral.sh/uv/install.sh | sh`.
3. Keep uv's download cache on scratch, so it does not fill the home quota. Add these two lines to `~/.bashrc`, then open a new shell:

       export UV_CACHE_DIR="$HOME/scratch/.uv-cache"
       export UV_LINK_MODE=copy

   `UV_LINK_MODE=copy` is needed because uv cannot hard-link files from scratch into home; they are different filesystems.
4. Clone the repository into home. Use the SSH URL if you have added an SSH key to GT GitHub, or the HTTPS URL `https://github.gatech.edu/hgujarathi3/CS7641-Group-23.git` with an access token.

       mkdir -p ~/projects && cd ~/projects
       git clone git@github.gatech.edu:hgujarathi3/CS7641-Group-23.git
       cd CS7641-Group-23

5. Put the data folder on scratch and link it into the repository:

       mkdir -p ~/scratch/CS7641-Group-23/data
       ln -s ~/scratch/CS7641-Group-23/data data
       echo "/data" >> .git/info/exclude

   The `.gitignore` rule `data/` only matches a real folder, not a link, so the last line hides the link from git on this machine only.
6. Build the environment, as on a laptop. The environment holds CUDA builds of PyTorch, about 6 GB, so this takes several minutes on the login node.

       uv sync --frozen --python 3.12

7. Download the data inside a short job, because converting the Azure trace can need more than the login node's 4 GiB:

       srun -p coc-cpu -q coc-ice -c 4 --mem=24G -t 1:00:00 uv run python scripts/download_data.py

   The compute node we tested could reach GitHub and Google Drive. If yours cannot, run the download on the login node instead.
8. Clean the data. This step needs no internet, about 1.5 GB of memory, and under a minute:

       srun -p coc-cpu -q coc-ice -c 4 --mem=8G -t 0:10:00 uv run python scripts/preprocess_data.py

The partition and QOS in these commands (`-p coc-cpu -q coc-ice`) are the ones our accounts can use. Check yours with `sacctmgr -nP show assoc user=$USER format=account,qos`. If `coc-ice` is not listed, drop both flags; jobs then go to the default `ice-cpu` partition.

### Option A: VS Code on a compute node

Use this to work in a notebook interactively.

Once, on your laptop, add this to `~/.ssh/config`, replacing `<gt-username>` (and add an `IdentityFile` line to both entries if you log in with a key):

    Host pace
        HostName login-ice.pace.gatech.edu
        User <gt-username>

    Host atl1-*
        HostName %h.pace.gatech.edu
        User <gt-username>
        ProxyJump pace

The second entry matches ICE compute node names, which start with `atl1-`, and reaches them through the login node.

Each time you work:

1. In a terminal on your laptop, connect with `ssh pace` and reserve a node:

       salloc -p coc-cpu -q coc-ice -c 4 --mem=24G -t 2:00:00

   When the job starts, the prompt moves to the compute node. Run `hostname` and note the short name, such as `atl1-1-02-004-15-2`. Leave this terminal open: closing it or typing `exit` ends the job.
2. In VS Code, run "Remote-SSH: Connect to Host..." and type that node name. The bottom-left corner of the window shows the node once you are connected.
3. Open the folder `~/projects/CS7641-Group-23`, open the notebook, select `.venv/bin/python` as the kernel, and run it.
4. When you are done, close the VS Code window and type `exit` in the `salloc` terminal to give the node back.

A few things to know:

- You can only SSH into a node while you have a job running on it. Otherwise ICE answers "Access denied by pam_slurm_adopt: you have no active jobs on this node".
- Your VS Code session runs inside the job, so it shares the job's cores and memory, and it is cut off when the job's time limit (`-t`) runs out. Save before then.
- If you want the reservation to survive closing the terminal, submit a placeholder job instead of `salloc`: `sbatch -p coc-cpu -q coc-ice -c 4 --mem=24G -t 2:00:00 --wrap "sleep 7200"`. `squeue -u $USER -o "%i %N"` shows its job id and node, and `scancel <job id>` ends it.
- Short jobs start fastest. Ask for the time you need rather than the maximum.

### Option B: run the whole notebook as a batch job

Use this to refresh a notebook's outputs without keeping a session open. From `notebooks/` on the login node:

    srun -p coc-cpu -q coc-ice -c 4 --mem=24G -t 0:20:00 uv run --frozen --with nbconvert jupyter nbconvert --to notebook --execute --inplace azure_eda.ipynb

`srun` waits for a node, runs every cell there, writes the outputs back into the notebook file, and returns. `--with nbconvert` adds nbconvert for this one command without changing `.venv`.

Viewing a notebook does not start a kernel, so you can open the result in VS Code while connected to the login node, or copy it to your laptop.
