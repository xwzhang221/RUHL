import numpy as np, os
from pathlib import Path


class Model:
    def __init__(self, *args):
        self.folder = Path(os.environ["RECORD_DIR"])
        self.batch = -1
        self.reset()

    def reset(self):
        self.batch += 1
        self.agents = {}
        self.count = 0

    def update_obs_batch(self, obs):
        self.obs = obs

    def get_action_batch(self, ids):
        from .policy import Agent

        assert len(ids) == len(self.obs)
        chunks = []
        for rank, (i, o) in enumerate(zip(ids, self.obs)):
            assert set(o) == {"vision", "state", "instruction"}
            if i not in self.agents:
                self.agents[i] = Agent()
                print("INIT", self.batch, i, o["instruction"])
            a = self.agents[i]
            chunk = a.act(o)
            assert len(chunk) == 8
            for cmd in chunk:
                assert len(cmd) == 4 and all(np.isfinite(v).all() for v in cmd.values())
            if self.count % 8 == 0:
                print("TRACE", self.batch, i, self.count * 8, a.summary())
            if os.environ.get("PILOT") and self.count % 2 == 0:
                np.savez(
                    self.folder / f"{i}_{self.count * 8}.npz",
                    instruction=o["instruction"],
                    **o["state"],
                    **{
                        k + "_" + f: x
                        for k, d in o["vision"].items()
                        for f, x in d.items()
                    },
                )
            chunks.append(chunk)
        self.count += 1
        return chunks
