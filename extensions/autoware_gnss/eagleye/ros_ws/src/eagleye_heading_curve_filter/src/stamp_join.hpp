#pragma once
#include <algorithm>
#include <cstdint>
#include <map>
#include <optional>
#include <tuple>
#include <utility>
#include <cstddef>

namespace measured_time {
template<class Message> std::int64_t stamp(const Message &m) {
  return static_cast<std::int64_t>(m.header.stamp.sec)*1000000000LL+m.header.stamp.nanosec;
}
template<class Message> class History {
 public:
  explicit History(std::size_t capacity=128):capacity_(capacity) {}
  void put(const Message &m) {
    values_[stamp(m)]=m;
    while(values_.size()>capacity_) values_.erase(values_.begin());
  }
  Message causal(std::int64_t t, bool strictly_before=false) const {
    auto p=strictly_before?values_.lower_bound(t):values_.upper_bound(t);
    return p==values_.begin()?Message{}:std::prev(p)->second;
  }
 private:
  std::size_t capacity_; std::map<std::int64_t,Message> values_;
};

template<class Trigger,class... Inputs> class Join {
 public:
  using Bundle=std::tuple<Trigger,Inputs...>;
  explicit Join(std::size_t capacity=128):capacity_(capacity) {}
  void trigger(const Trigger &m) {
    auto t=stamp(m);
    if(t<=last_){++late;return;}
    pending_[t]=m;
    while(pending_.size()>capacity_){pending_.erase(pending_.begin());++dropped;}
  }
  template<std::size_t I> void input(const std::tuple_element_t<I,std::tuple<Inputs...>> &m) {
    auto &q=std::get<I>(inputs_);auto t=stamp(m);
    if(!q.empty() && t<q.rbegin()->first){++out_of_order;return;}
    q[t]=m;
    while(q.size()>capacity_)q.erase(q.begin());
  }
  std::optional<Bundle> pop() {
    while(!pending_.empty()) {
      auto t=pending_.begin()->first;
      if(complete(t,std::index_sequence_for<Inputs...>{})) {
        auto value=bundle(t,std::index_sequence_for<Inputs...>{});pending_.erase(pending_.begin());last_=t;++processed;return value;
      }
      // Each exact stream is monotonic. Once it advances past a missing stamp,
      // that measurement cannot arrive; never substitute its neighbour.
      if(impossible(t,std::index_sequence_for<Inputs...>{})) {pending_.erase(pending_.begin());++dropped;continue;}
      return std::nullopt;
    }
    return std::nullopt;
  }
  std::size_t waiting() const{return pending_.size();}
  std::uint64_t processed=0,dropped=0,late=0,out_of_order=0;
 private:
  template<std::size_t... I> bool complete(std::int64_t t,std::index_sequence<I...>) const {
    return ((std::get<I>(inputs_).count(t)>0)&&...);
  }
  template<class Map> static bool skipped(const Map &q,std::int64_t t) {
    return !q.empty() && q.rbegin()->first>t && q.count(t)==0;
  }
  template<std::size_t... I> bool impossible(std::int64_t t,std::index_sequence<I...>) const {
    return (skipped(std::get<I>(inputs_),t)||...);
  }
  template<std::size_t... I> Bundle bundle(std::int64_t t,std::index_sequence<I...>) const {
    return std::make_tuple(pending_.at(t),std::get<I>(inputs_).at(t)...);
  }
  std::size_t capacity_;std::int64_t last_=-1;
  std::map<std::int64_t,Trigger> pending_;
  std::tuple<std::map<std::int64_t,Inputs>...> inputs_;
};
}
