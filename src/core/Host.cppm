// Author: UnusMundusWave
//
// Halo — host: the engine on its own thread. The OpenAI server and the interface hand it generations; one runs at a time, in order of arrival.
module;
#include <atomic>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>
export module halo.host;
import halo.util;
import halo.model;
import halo.session;

export namespace halo {

struct Job {
    std::vector<u32> prompt; usize max = 1 << 20; Sampling sampling; u32 eos = ~0u; Thought thought;
    std::function<void()> started; std::function<bool(u32)> token; std::function<void(const Stats&, const std::string& error)> done; // on the engine thread: they must return at once
    std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false); bool fromPage = false;
    bool plain = false; // written word by word, without drafts: every word is then measured
    std::function<void(Model&)> task; // instead of a generation: something else to do with the engine alone; the conversation is forgotten
};

class Host {
public:
    using Load = std::function<std::unique_ptr<Model>()>;
    /// `begins` is told of every generation, from any client, on the engine thread and before its first step.
    Host(Load load, usize drafts, std::function<void(const Job&)> begins = {}) : begins_(std::move(begins)), thread_([this, load = std::move(load), drafts](std::stop_token s) { loop(s, load, drafts); }) {}
    ~Host() { thread_.request_stop(); if (const auto c = current(); c) *c = true; wake_.notify_all(); }
    Host(const Host&) = delete; Host& operator=(const Host&) = delete;

    /// Waits for the end of the loading; throws what it threw.
    void ready() { std::unique_lock l(m_); state_.wait(l, [&] { return loaded_ || failure_; }); if (failure_) std::rethrow_exception(failure_); }
    /// The one that computes. Null while the model is loading, or if the loading failed.
    Model* engine() { const std::scoped_lock l(m_); return loaded_ ? engine_.get() : nullptr; }
    std::string failure() { const std::scoped_lock l(m_); if (!failure_) return {}; try { std::rethrow_exception(failure_); } catch (const std::exception& e) { return e.what(); } }
    usize waiting() { const std::scoped_lock l(m_); return jobs_.size() + (running_ ? 1 : 0); }
    void submit(Job j) { { const std::scoped_lock l(m_); jobs_.push_back(std::move(j)); } wake_.notify_all(); }
    /// Asked by the interface; applied between two steps.
    void look(const ProbeLevels& v) { { const std::scoped_lock l(m_); wanted_ = v; } wake_.notify_all(); }
    void drafts(usize n) { drafts_ = n; }
    /// Steering of the answers asked by the page, and of no others. An empty vector removes it. Applied between two steps.
    void steer(usize block, std::vector<float> v) { const std::scoped_lock l(m_); push_ = v.empty() ? nullptr : std::make_shared<const Push>(block, std::move(v)); }
    /// Runs `f` on the engine thread, between two steps or when nothing runs.
    void soon(std::function<void(Model&)> f) { { const std::scoped_lock l(m_); soon_.push_back(std::move(f)); } wake_.notify_all(); }

private:
    struct Push { usize block; std::vector<float> v; };
    std::shared_ptr<const Push> push_, applied_; std::vector<std::function<void(Model&)>> soon_; ProbeLevels levels_;
    std::mutex m_; std::condition_variable wake_, state_; std::deque<Job> jobs_; std::unique_ptr<Model> engine_; bool loaded_ = false; std::exception_ptr failure_; std::optional<ProbeLevels> wanted_; std::shared_ptr<std::atomic<bool>> running_; std::atomic<usize> drafts_ = ~usize{0}; std::function<void(const Job&)> begins_;
    std::jthread thread_; // last member: it stops before the rest goes away

    std::shared_ptr<std::atomic<bool>> current() { const std::scoped_lock l(m_); return running_; }
    void loop(std::stop_token stop, const Load& load, usize drafts) {
        try { auto e = load(); const std::scoped_lock l(m_); engine_ = std::move(e); loaded_ = true; } catch (...) { const std::scoped_lock l(m_); failure_ = std::current_exception(); } state_.notify_all();
        if (!engine_) { fail(stop); return; } Session s(*engine_, drafts);
        const auto probes = [&] { std::optional<ProbeLevels> v; std::vector<std::function<void(Model&)>> now; { const std::scoped_lock l(m_); v = std::exchange(wanted_, std::nullopt); now.swap(soon_); } if (v) { levels_ = *v; engine_->look(*v); } for (const auto& f : now) f(*engine_); };
        const auto push = [&](bool page) { std::shared_ptr<const Push> p; if (page) { const std::scoped_lock l(m_); p = push_; } if (p == applied_) return; if (p) engine_->steer(p->block, p->v, 1); else engine_->straight(); applied_ = std::move(p); };
        while (!stop.stop_requested()) {
            std::optional<Job> j; { std::unique_lock l(m_); wake_.wait(l, [&] { return stop.stop_requested() || !jobs_.empty() || wanted_ || !soon_.empty(); }); if (stop.stop_requested()) return; if (!jobs_.empty()) { j = std::move(jobs_.front()); jobs_.pop_front(); running_ = j->cancelled; } }
            probes(); if (!j) continue; s.drafts = j->plain ? 0 : std::min(drafts_.load(), drafts); Stats st; std::string error; const auto off = j->cancelled;
            if (j->task) { push(false); try { if (!*off) j->task(*engine_); } catch (const std::exception& e) { error = e.what(); } s.forget(); engine_->look(levels_); { const std::scoped_lock l(m_); running_.reset(); } j->done(st, error); continue; }
            push(j->fromPage); s.between = [&] { probes(); push(j->fromPage); return !*off; };
            try { if (*off) st.stop = "abort"; else { if (begins_) begins_(*j); if (j->started) j->started(); st = s.run(j->prompt, j->max, j->sampling, j->eos, nullptr, [&](u32 t) { return j->token(t) && !*off; }, j->thought); } } catch (const std::exception& e) { error = e.what(); s.forget(); }
            s.between = {}; { const std::scoped_lock l(m_); running_.reset(); } j->done(st, error);
        }
    }
    /// The model could not be loaded: every request gets the reason.
    void fail(std::stop_token stop) { const auto why = failure(); while (!stop.stop_requested()) { std::unique_lock l(m_); wake_.wait(l, [&] { return stop.stop_requested() || !jobs_.empty(); }); while (!jobs_.empty()) { auto j = std::move(jobs_.front()); jobs_.pop_front(); l.unlock(); j.done({}, why); l.lock(); } } }
};

} // namespace halo
