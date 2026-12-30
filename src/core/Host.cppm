// Author: UnusMundusWave
//
// Halo — host: the engine on its own thread. The OpenAI server and the interface hand it generations; they start in order of arrival, as many at once as the model keeps conversations, and move forward in turn.
module;
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <functional>
#include <list>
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
import halo.picture;
import halo.session;

export namespace halo {

struct Job {
    std::vector<u32> prompt; usize max = 1 << 20; Sampling sampling; u32 eos = ~0u; Thought thought;
    std::function<void()> started; std::function<bool(u32)> token; std::function<void(const Stats&, const std::string& error)> done; // on the engine thread: they must return at once
    usize start = 0; ///< tokens at the beginning of the prompt that other conversations may share
    std::shared_ptr<std::atomic<bool>> cancelled = std::make_shared<std::atomic<bool>>(false); bool fromPage = false;
    std::vector<std::shared_ptr<Picture>> pictures; ///< the images of the prompt, held until the answer is over
    bool plain = false; // written word by word, without drafts: every word is then measured
    std::function<void(Model&)> task; // instead of a generation: something else to do with the engine alone; the conversation is forgotten
};

class Host {
public:
    using Load = std::function<std::unique_ptr<Model>()>;
    /// `begins` is told of every generation, from any client, on the engine thread and before its first step.
    Host(Load load, usize drafts, std::function<void(const Job&)> begins = {}) : begins_(std::move(begins)), thread_([this, load = std::move(load), drafts](std::stop_token s) { loop(s, load, drafts); }) {}
    ~Host() { thread_.request_stop(); { const std::scoped_lock l(m_); for (const auto& c : running_) *c = true; } wake_.notify_all(); }
    Host(const Host&) = delete; Host& operator=(const Host&) = delete;

    /// Waits for the end of the loading; throws what it threw.
    void ready() { std::unique_lock l(m_); state_.wait(l, [&] { return loaded_ || failure_; }); if (failure_) std::rethrow_exception(failure_); }
    /// The one that computes. Null while the model is loading, or if the loading failed.
    Model* engine() { const std::scoped_lock l(m_); return loaded_ ? engine_.get() : nullptr; }
    std::string failure() { const std::scoped_lock l(m_); if (!failure_) return {}; try { std::rethrow_exception(failure_); } catch (const std::exception& e) { return e.what(); } }
    usize waiting() { const std::scoped_lock l(m_); return jobs_.size() + running_.size(); }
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
    std::mutex m_; std::condition_variable wake_, state_; std::deque<Job> jobs_; std::unique_ptr<Model> engine_; bool loaded_ = false; std::exception_ptr failure_; std::optional<ProbeLevels> wanted_; std::vector<std::shared_ptr<std::atomic<bool>>> running_; std::atomic<usize> drafts_ = ~usize{0}; std::function<void(const Job&)> begins_;
    std::jthread thread_; // last member: it stops before the rest goes away

    static constexpr double SLICE = 5; ///< seconds an answer goes on before another one gets its turn
    struct Live { Job job; std::unique_ptr<Session::Turn> turn; };
    void loop(std::stop_token stop, const Load& load, usize drafts) {
        try { auto e = load(); const std::scoped_lock l(m_); engine_ = std::move(e); loaded_ = true; } catch (...) { const std::scoped_lock l(m_); failure_ = std::current_exception(); } state_.notify_all();
        if (!engine_) { fail(stop); return; } Session s(*engine_, drafts);
        const auto probes = [&] { std::optional<ProbeLevels> v; std::vector<std::function<void(Model&)>> now; { const std::scoped_lock l(m_); v = std::exchange(wanted_, std::nullopt); now.swap(soon_); } if (v) { levels_ = *v; engine_->look(*v); } for (const auto& f : now) f(*engine_); };
        const auto push = [&](bool page) { std::shared_ptr<const Push> p; if (page) { const std::scoped_lock l(m_); p = push_; } if (p == applied_) return; if (p) engine_->steer(p->block, p->v, 1); else engine_->straight(); applied_ = std::move(p); };
        const auto over = [&](Job& j, const Stats& st, const std::string& error) { { const std::scoped_lock l(m_); std::erase(running_, j.cancelled); } j.done(st, error); };
        const auto alone = [&](const Job& j) { return j.task || (j.fromPage && push_); }; // a task, or an answer that is steered, shares the model with no other
        std::list<Live> live; auto now = live.end(); auto since = std::chrono::steady_clock::now();
        // whose turn it is: the first one that has not begun, else the one that comes after
        const auto next = [&](std::list<Live>::iterator after) { since = std::chrono::steady_clock::now(); now = std::ranges::find_if(live, [](const Live& x) { return !x.turn->begun; }); if (now == live.end()) now = after == live.end() ? live.begin() : after; };
        while (true) {
            std::optional<Job> j; {
                std::unique_lock l(m_); if (live.empty()) wake_.wait(l, [&] { return stop.stop_requested() || !jobs_.empty() || wanted_ || !soon_.empty(); }); if (stop.stop_requested()) break;
                if (!jobs_.empty() && (live.empty() || (live.size() < engine_->seats() && !alone(jobs_.front()) && std::ranges::none_of(live, [&](const Live& x) { return alone(x.job); })))) { j = std::move(jobs_.front()); jobs_.pop_front(); running_.push_back(j->cancelled); }
            }
            probes(); if (j && j->task) { push(false); std::string error; try { if (!*j->cancelled) j->task(*engine_); } catch (const std::exception& e) { error = e.what(); } s.forget(); engine_->look(levels_); over(*j, {}, error); continue; }
            if (j) { // a new answer takes its place among the others
                Stats st; st.stop = "abort"; std::string error; push(j->fromPage);
                try { if (!*j->cancelled) { if (begins_) begins_(*j); if (j->started) j->started(); auto t = s.begin(j->prompt, j->max, j->sampling, j->eos, nullptr, j->token, j->thought, j->start); live.push_back({std::move(*j), std::move(t)}); j.reset(); if (live.size() == 1) next(live.begin()); } } catch (const std::exception& e) { error = e.what(); if (live.empty()) s.forget(); } if (j) over(*j, st, error); continue;
            }
            if (live.empty()) continue; auto& x = *now; const auto off = x.job.cancelled; s.drafts = x.job.plain ? 0 : std::min(drafts_.load(), drafts); push(x.job.fromPage); s.between = [&] { probes(); push(x.job.fromPage); return !*off; };
            bool more = false; std::string error; try { more = s.go(*x.turn); } catch (const std::exception& e) { error = e.what(); s.drop(*x.turn); } s.between = {};
            if (!more) { over(x.job, x.turn->stats, error); next(live.erase(now)); } else if (live.size() > 1 && !x.turn->opening() && std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count() > SLICE) next(std::next(now));
        }
        for (auto& x : live) { x.turn->stats.stop = "abort"; over(x.job, x.turn->stats, {}); }
    }
    /// The model could not be loaded: every request gets the reason.
    void fail(std::stop_token stop) { const auto why = failure(); while (!stop.stop_requested()) { std::unique_lock l(m_); wake_.wait(l, [&] { return stop.stop_requested() || !jobs_.empty(); }); while (!jobs_.empty()) { auto j = std::move(jobs_.front()); jobs_.pop_front(); l.unlock(); j.done({}, why); l.lock(); } } }
};

} // namespace halo
