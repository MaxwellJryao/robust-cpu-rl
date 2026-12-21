// Keep Gymnasium and MuJoCo arithmetic unchanged. Use three sleeping worker threads
// and the calling thread, each responsible for a disjoint group of environments.
#define batch serial_batch
#include "rollout.cpp"
#undef batch
#include <array>
#include <thread>
#include <mutex>
#include <condition_variable>

namespace {
struct Work {
    mjModel** ms;
    mjData** ds;
    int n, task, skip;
    const float* acts;
    double* obs;
    float* reward;
    int* counts;

    void run(int id) const {
        int lo = (n * id)/4, hi = (n * (id+1))/4;
        if (lo == hi) return;
        auto m = ms[lo];
        const int obs_dim = m->nq + m->nv - (task == 2 ? 2 : 1);
        serial_batch(ms+lo, ds+lo, hi-lo, task, skip, acts+lo*m->nu,
                     obs+lo*obs_dim, reward+lo, counts+lo);
    }
};

// The vectorized simulator calls batch synchronously from one thread.
class Pool {
    std::mutex mut, caller;
    std::condition_variable ready, done;
    Work item{};
    bool closing = false;
    unsigned generation = 0, left = 0;
    std::array<std::thread,3> threads;

    void worker(int slot) {
        unsigned last = 0;
        std::unique_lock<std::mutex> lk(mut);
        while (true) {
            ready.wait(lk, [&] { return last != generation || closing; });
            if (closing) return;
            last = generation;
            Work w = item;
            lk.unlock();
            w.run(slot);
            lk.lock();
            if (--left == 0) done.notify_one();
        }
    }
public:
    Pool() {
        for (int i=0; i<3; ++i) threads[i]=std::thread(&Pool::worker, this, i+1);
    }
    ~Pool() {
        { std::lock_guard<std::mutex> guard(mut); closing=true; }
        ready.notify_all();
        for (auto& t:threads) t.join();
    }
    void execute(const Work& w) {
        std::lock_guard<std::mutex> guard(caller);
        {
            std::lock_guard<std::mutex> lk(mut);
            item=w; ++generation; left=3;
        }
        ready.notify_all();
        w.run(0);
        std::unique_lock<std::mutex> lk(mut);
        done.wait(lk, [&] { return left == 0; });
    }
};
}

extern "C" void batch(mjModel** ms, mjData** ds, int n, int task, int skip,
                      const float* acts, double* obs, float* rews, int* counts) {
    static Pool pool;
    pool.execute({ms,ds,n,task,skip,acts,obs,rews,counts});
}
