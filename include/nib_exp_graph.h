#pragma once
// EXPERIMENT helper shared by the engine (decode / verify graphs) and the DSpark drafter (draft graphs).
// Timing only: NIB_EXP_DUP / NIB_EXP_DROP produce wrong outputs.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

namespace inkling {
#define NIB_EXP_CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { std::fprintf(stderr, "[exp] %s failed: %s\n", #x, hipGetErrorString(e_)); std::abort(); } } while (0)
// EXPERIMENT (timing only, wrong output when DUP/DROP is used):
//   NIB_EXP_LIST=1          print the decode graph's kernel histogram (first-seen order, count)
//   NIB_EXP_DUP=a,b,...     every kernel node whose name contains one of the substrings is followed by an
//                           identical copy (the copy runs with a warm instruction cache)
//   NIB_EXP_DROP=a,b,...    every matching kernel node is removed (its predecessors feed its successors)
inline void exp_graph_surgery(hipGraph_t g, hipStream_t st, int verify_m, bool is_draft = false) {
    const char * le = std::getenv("NIB_EXP_LIST");
    const char * de = std::getenv("NIB_EXP_DUP");
    const char * re = std::getenv("NIB_EXP_DROP");
    if (!(le && le[0]) && !(de && de[0]) && !(re && re[0])) return;
    // NIB_EXP_TARGET: "decode" (default), "verify" (all verify graphs) or "verify<m>" (only that m).
    const char * tg = std::getenv("NIB_EXP_TARGET");
    const std::string target = (tg && tg[0]) ? tg : "decode";
    if (is_draft) {
        if (target != "draft") return;
    } else if (verify_m == 0 ? (target != "decode") : (target.rfind("verify", 0) != 0 ||
                                (target.size() > 6 && std::atoi(target.c_str() + 6) != verify_m))) {
        return;
    }
    if (verify_m > 0) std::fprintf(stderr, "[exp] verify(m=%d) graph:\n", verify_m);
    auto split = [](const char * e) {
        std::vector<std::string> v; if (!(e && e[0])) return v;
        std::string cur; for (const char * c = e; *c; ++c) { if (*c == ',') { if (!cur.empty()) v.push_back(cur); cur.clear(); } else cur += *c; }
        if (!cur.empty()) v.push_back(cur);
        return v; };
    const std::vector<std::string> dup = split(de), drop = split(re);
    size_t n = 0; NIB_EXP_CHECK(hipGraphGetNodes(g, nullptr, &n));
    std::vector<hipGraphNode_t> nodes(n); NIB_EXP_CHECK(hipGraphGetNodes(g, nodes.data(), &n));
    std::vector<std::string> order; std::map<std::string, int> cnt;
    int ndup = 0, ndrop = 0;
    for (hipGraphNode_t nd : nodes) {
        hipGraphNodeType ty; NIB_EXP_CHECK(hipGraphNodeGetType(nd, &ty));
        if (ty != hipGraphNodeTypeKernel) continue;
        hipKernelNodeParams kp{}; NIB_EXP_CHECK(hipGraphKernelNodeGetParams(nd, &kp));
        const char * nm = hipKernelNameRefByPtr(kp.func, st);
        std::string name = nm ? nm : "?";
        if (!cnt.count(name)) order.push_back(name);
        cnt[name]++;
        auto match = [&](const std::vector<std::string> & v) { for (auto & k : v) if (name.find(k) != std::string::npos) return true; return false; };
        size_t nsucc = 0; NIB_EXP_CHECK(hipGraphNodeGetDependentNodes(nd, nullptr, &nsucc));
        std::vector<hipGraphNode_t> succ(nsucc); if (nsucc) NIB_EXP_CHECK(hipGraphNodeGetDependentNodes(nd, succ.data(), &nsucc));
        if (match(drop)) {
            size_t npred = 0; NIB_EXP_CHECK(hipGraphNodeGetDependencies(nd, nullptr, &npred));
            std::vector<hipGraphNode_t> pred(npred); if (npred) NIB_EXP_CHECK(hipGraphNodeGetDependencies(nd, pred.data(), &npred));
            NIB_EXP_CHECK(hipGraphDestroyNode(nd));
            for (auto & a : pred) for (auto & b : succ) NIB_EXP_CHECK(hipGraphAddDependencies(g, &a, &b, 1));
            ++ndrop;
        } else if (match(dup)) {
            hipGraphNode_t cp = nullptr;
            NIB_EXP_CHECK(hipGraphAddKernelNode(&cp, g, &nd, 1, &kp));
            for (auto & b : succ) { NIB_EXP_CHECK(hipGraphRemoveDependencies(g, &nd, &b, 1)); NIB_EXP_CHECK(hipGraphAddDependencies(g, &cp, &b, 1)); }
            ++ndup;
        }
    }
    if (le && le[0]) {
        std::fprintf(stderr, "[exp] decode graph kernels (first-seen order):\n");
        for (auto & k : order) std::fprintf(stderr, "[exp] %4d  %s\n", cnt[k], k.c_str());
    }
    if (ndup || ndrop) std::fprintf(stderr, "[exp] graph surgery: %d nodes duplicated, %d dropped\n", ndup, ndrop);
}

} // namespace inkling
