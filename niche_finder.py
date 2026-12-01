from NSGA_miner import NSGA_miner
from concurrent.futures import ProcessPoolExecutor
import time
import gc



def run_miner(miner, cycles=10):
    miner.load_popn()
    for i in range(cycles):
        miner.batch_fitness()
        miner.compute_alphas()
        survivors = miner.select_survivors()
        miner.cross_mutate(survivors)
        miner.prune_memos()
    return miner.select_survivors()



cycles = 2
convergence = False
ext_pop = {}
for _ in range(3):
    miner = NSGA_miner(sys_username=None, subdir="test5", EP=ext_pop,
                    cmode="random", init_method="p",
                    metrics=["alg_con", "norm_fiedler", "length"],
                    pop_cap=100, mut_rate=0.05, k_range=(50, 2000), smoothing_alpha=0,
                    toprint=True, cycle_limit=1, batch_size=8, conv_limit=cycles)
    miner.init_coocm()
    miner.load_popn()
    completed = miner.cycle
    to_run = cycles - completed
    for i in range(to_run):
        miner.batch_fitness()
        miner.compute_alphas()
        survivors = miner.select_survivors()
        miner.cross_mutate(survivors)
        miner.prune_memos()
        miner.cycle += 1
        if i == to_run - 1:
            miner.status = True
        miner.save_popn()
        gc.collect()
    miner.batch_fitness()
    survivors = miner.select_survivors()
    ext_pop = miner.compute_ep_weights(survivors)
miner.kde_plot_popn()


# h = 4
# s = time.time()
# if __name__ == "__main__":
#     miners = []
#     for i in range(h):
#         ngm = NSGA_miner(smoothing_alpha=0, uniform=True, 
#                      pop_cap=1000, mut_rate=0.05, k_range=(2, 3), 
#                      toprint=False, metrics=["sup", "conf"])
#         miners.append(ngm)
    
#     with ProcessPoolExecutor(max_workers=h) as executor:
#         results = list(executor.map(run_miner, miners))
    
#     e = time.time()

#     niches = set(results[0])
#     for result in results[1:]:
#         niches &= set(result)
#     print(len(niches))
#     print(e - s, "Time")