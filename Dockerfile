FROM python:3.12-slim-bookworm
ENV OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES="" MUJOCO_GL=disable PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends g++ libgl1 && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/rl
COPY requirements.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
RUN pip install --no-cache-dir packaging==26.2
COPY build.sh ./
COPY core ./core
RUN bash build.sh && mkdir -p /workspace && chown 65534:65534 /workspace
RUN python -c "import gymnasium as gym, torch; e=gym.make('HalfCheetah-v5'); e.reset(seed=1); e.step(e.action_space.sample()); e.close(); assert not torch.cuda.is_available()"
COPY recipes ./recipes
USER 65534:65534
WORKDIR /workspace
CMD ["python","-I","-B","/opt/rl/core/benchmark.py","/workspace/candidate"]
