"""Run the v85 league trainer with collection served by the GPU.

    python train_gpu.py            # same run the trainer does, GPU-served
    COLLECT_MODE=sequential python train_gpu.py     # stock path, for an A/B

THE TRAINER FILE IS NOT MODIFIED. main() is called exactly as it ships; two of
its module globals are rebound first:

    _build_collect_args  -> builds the GPU worker args (and registers this
                            round's model table with the server)
    _play_games_worker   -> the generator-scheduled GPU worker

main() calls `pool.map_async(_play_games_worker, _build_collect_args(...))` and
then `_aggregate_results(_pf.get())`. Both replacements keep those signatures and
the six-tuple return, so the async pipeline, the Elo update, the opponent
buffers, checkpointing, evaluation and the gauntlet all run untouched. Evaluation
still uses the stock CPU workers -- it ships a state_dict to each worker and runs
greedy games, a different path this does not touch.

WHY A THREAD. main() deliberately dispatches the NEXT round's collection before
running ppo_update on this one, so the workers play while the GPU updates. The
inference server therefore has to be answering requests during ppo_update, which
means it cannot be a loop in the main thread. It runs as a daemon thread that
polls the shared-memory slots; it syncs only its OWN streams (never
torch.cuda.synchronize) so an inference tick never blocks on the PPO backward
pass, and captures graphs in thread_local error mode so concurrent PPO work
cannot invalidate a capture.
"""
import os
import sys
import threading
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import v85_trainer as T


class ServerThread(threading.Thread):
    def __init__(self, server, idle_sleep=0.0002, idle_after=64):
        super().__init__(daemon=True, name="gpu-infer")
        self.server, self.idle_sleep, self.idle_after = server, idle_sleep, idle_after
        self._stop = threading.Event()
        self.error = None

    def run(self):
        idle = 0
        try:
            while not self._stop.is_set():
                if self.server.srv.step():
                    idle = 0
                else:
                    idle += 1
                    if idle >= self.idle_after:
                        time.sleep(self.idle_sleep)
        except BaseException as exc:          # noqa: BLE001 - surfaced below
            # A dead server thread would hang every worker on a request that is
            # never answered, with no traceback anywhere. Record it and let the
            # watchdog turn it into a visible failure.
            self.error = exc
            import traceback
            traceback.print_exc()

    def stop(self):
        self._stop.set()


def install(server):
    """Rebind the trainer's two collection entry points onto the GPU path."""
    import gpu_collect

    def build_args(model, elo, round_id=0, total_games=None, archive_paths=(),
                   opp_versions=None):
        args, specs = server._build_args(elo, round_id,
                                         total_games or T.GAMES_PER_ROUND,
                                         archive_paths, opp_versions or {})
        # Safe to swap the table here: main() only builds the next round's args
        # after _pf.get() has returned, so no request from the previous round is
        # still outstanding, and the workers that will use these ids have not
        # been dispatched yet.
        server.registry.set_table(specs, learner=model)
        return args

    T._build_collect_args = build_args
    T._play_games_worker = gpu_collect._gpu_play_games_worker


def main():
    mode = os.environ.get("COLLECT_MODE", "gpu").lower()
    if mode == "sequential":
        print("[train_gpu] COLLECT_MODE=sequential -- running the stock CPU "
              "collection path", flush=True)
        T.main()
        return

    import gpu_collect
    # No learner is passed: main() builds its own, and build_args binds THAT
    # object on the first call. Graphs then capture pointers to the tensors
    # main() actually trains, so every optimizer step is picked up for free --
    # and nothing allocates a throwaway 52 MB placeholder to hold in the
    # meantime.
    server = gpu_collect.Server()
    install(server)
    thread = ServerThread(server)
    thread.start()
    try:
        T.main()
    finally:
        thread.stop()
        thread.join(timeout=5)
        print(f"[gpu-infer] final {server.srv.report()}", flush=True)
        server.close()


if __name__ == "__main__":
    main()
