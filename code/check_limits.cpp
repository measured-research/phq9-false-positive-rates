// The box cover used by check_limits.R. License: MIT, Copyright (c) 2026 Ming-Chih Kao.
// "The lemma" is the lemma in the Supplementary Appendix, section Proofs: an upper bound over a box of trait values.
//
// One formula covers all eleven models of Table S2 (check_limits.R fills in the numbers):
//   C_ik = P(X_i >= k) = L(b1_ik + sum_j a1_ij z_j) * L(b2_ik + sum_j a2_ij z_j + w_ik * exp(s * z_2)),
// with L(x) = 1 / (1 + exp(-x)) and z the traits, each with mean 0 and variance 1. A part that a model does not have
// has b = Inf, so that L = 1. Only the answering style models have w (w_i1 > 0, w_i2 = 0, w_i3 < 0); there z_2 is the style.
#include <Rcpp.h>
#include <vector>
#include <algorithm>
using namespace Rcpp;

const int ITEMS = 9, TOP = 27;                    // nine items scored 0 to 3; the sum runs from 0 to 27
const double MARGIN = 1e-9;                       // safety margin; rounding_error in check_limits.R bounds the error it must cover

struct Box { double lo[4], hi[4], bound; };       // at most four traits; bound: that of the box it was cut from
bool lower(const Box& A, const Box& B) { return A.bound < B.bound; }
struct Score { double p[TOP + 1], cum[TOP + 1]; };   // P(S = s) and P(S <= s)

struct Model {
  int d; double rho, s; bool two; NumericMatrix b1, a1, b2, a2, w;
  Model(List m) : d(m["d"]), rho(m["rho"]), s(m["s"]), two(m["two"]), b1(as<NumericMatrix>(m["b1"])), a1(as<NumericMatrix>(m["a1"])),
    b2(as<NumericMatrix>(m["b2"])), a2(as<NumericMatrix>(m["a2"])), w(as<NumericMatrix>(m["w"])) {}
};

double L(double x) { return 1 / (1 + std::exp(-x)); }

// Largest (up = true) or smallest value of sum_j a_ij z_j over the box: a trait with a positive slope is put at its upper
// end for the largest value, one with a negative slope (movement on the somatic factor, for example) at its lower end.
double corner(const NumericMatrix& a, int i, const Box& B, int d, bool up) {
  double x = 0;
  for (int j = 0; j < d; j++) x += a(i, j) * (((a(i, j) > 0) == up) ? B.hi[j] : B.lo[j]);
  return x;
}

// The distribution of the sum when every C_ik is replaced by its upper bound (up = true) or its lower bound over the box.
// Each part of the product is bounded by itself, so both bounds hold for every person in the box, also when the two parts
// or the style and the severity cannot reach their extremes together. The bounds are nonincreasing in k, as the lemma asks:
// the b fall with k, the trait sums do not depend on k, and w_i1 e > 0 > w_i3 e for every e = exp(s * style) > 0.
// For a box that is one point, both choices of up give that person's own distribution.
Score score(const Model& M, const Box& B, bool up) {
  Score S; std::fill(S.p, S.p + TOP + 1, 0.0); S.p[0] = 1;
  double e_lo = 0, e_hi = 0;
  if (M.s > 0) { e_lo = std::exp(M.s * B.lo[1]); e_hi = std::exp(M.s * B.hi[1]); }
  for (int i = 0; i < ITEMS; i++) {
    double x1 = M.two ? corner(M.a1, i, B, M.d, up) : 0, x2 = corner(M.a2, i, B, M.d, up), C[3];
    for (int k = 0; k < 3; k++) {                 // k = 0, 1, 2 here is an answer of 1, 2, 3 or higher
      double w = M.w(i, k);                       // style raises C_i1 (w > 0) and lowers C_i3 (w < 0): opposite ends
      C[k] = L(M.b2(i, k) + x2 + w * (((w > 0) == up) ? e_hi : e_lo));
      if (M.two) C[k] *= L(M.b1(i, k) + x1);
    }
    double q[4] = {1 - C[0], C[0] - C[1], C[1] - C[2], C[2]};   // chances of the answers 0, 1, 2, 3
    for (int t = 3 * (i + 1); t >= 0; t--) {      // add item i to the sum of the items before it
      double x = 0;
      for (int k = 0; k < 4 && k <= t; k++) x += S.p[t - k] * q[k];
      S.p[t] = x;
    }
  }
  double c = 0; for (int t = 0; t <= TOP; t++) S.cum[t] = c += S.p[t];
  return S;
}

// Chance of the rule when baselines are copies of Base and follow-ups copies of Follow. Same person twice: the rate itself.
// Upper bounds for Base and lower bounds for Follow: the bound of the lemma.
double chance(const Score& Base, const Score& Follow, int drop, bool confirmed) {
  double x = 0;
  if (!confirmed) { for (int t = drop; t <= TOP; t++) x += Base.p[t] * Follow.cum[t - drop]; return x; }
  for (int t = 2 * drop; t <= 2 * TOP; t++) {     // t = B1 + B2; both follow-ups must be at most t / 2 - drop
    double two = 0;
    for (int u = std::max(0, t - TOP); u <= std::min(t, TOP); u++) two += Base.p[u] * Base.p[t - u];
    double f = Follow.cum[(t - 2 * drop) / 2];    // integer division rounds a half point down
    x += two * f * f;
  }
  return x;
}

// The region is q(z) <= r2 with q(z) = (z1^2 - 2 rho z1 z2 + z2^2) / (1 - rho^2) + z3^2 + z4^2; q is chi-square.
double q12(double x, double y, double rho) { return (x * x - 2 * rho * x * y + y * y) / (1 - rho * rho); }
double clamp(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }
double distance(const Model& M, const double* z) {
  double q = M.d == 1 ? z[0] * z[0] : q12(z[0], z[1], M.rho);
  for (int j = 2; j < M.d; j++) q += z[j] * z[j];
  return q;
}
// Smallest q over a box. The part with z1 and z2 is convex with its minimum at 0: if the rectangle does not hold 0, the
// smallest value is on one of its four sides, and on the side z1 = c it is at z2 = rho * c or at the end nearest to it.
double nearest(const Model& M, const Box& B) {
  double q, n[4];
  for (int j = 0; j < M.d; j++) n[j] = clamp(0, B.lo[j], B.hi[j]);
  if (M.d == 1) return n[0] * n[0];
  if (n[0] == 0 && n[1] == 0) q = 0; else {
    q = R_PosInf;
    for (double x : {B.lo[0], B.hi[0]}) q = std::min(q, q12(x, clamp(M.rho * x, B.lo[1], B.hi[1]), M.rho));
    for (double y : {B.lo[1], B.hi[1]}) q = std::min(q, q12(clamp(M.rho * y, B.lo[0], B.hi[0]), y, M.rho));
  }
  for (int j = 2; j < M.d; j++) q += n[j] * n[j];
  return q;
}

// Where to cut a box: across the trait that moves the answers most. Any choice is valid; this one only saves time.
int widest(const Model& M, const Box& B) {
  int best = 0; double most = -1;
  for (int j = 0; j < M.d; j++) {
    double x = 0;
    for (int i = 0; i < ITEMS; i++) x += (std::fabs(M.a1(i, j)) + std::fabs(M.a2(i, j))) * (B.hi[j] - B.lo[j]);
    if (M.s > 0 && j == 1) for (int i = 0; i < ITEMS; i++) x += (M.w(i, 0) - M.w(i, 2)) / 3 * (std::exp(M.s * B.hi[1]) - std::exp(M.s * B.lo[1]));
    if (x > most) { most = x; best = j; }
  }
  return best;
}

// The check. limit: a proportion. drop, confirmed: the rule.
// r2: squared radius of the region. people (tests only): one person per row; held says who was in an accepted box.
// [[Rcpp::export]]
List cover(List model, int drop, bool confirmed, double limit, double r2, double max_boxes, NumericMatrix people) {
  Model M(model); Box B; double boxes = 0, largest_bound = 0, highest = 0; NumericVector person(M.d); std::string verdict = "PASS";
  IntegerVector held(people.nrow());
  double r = std::sqrt(r2) * (1 + MARGIN);        // variances are 1, so nobody in the region has a trait beyond +-r
  for (int j = 0; j < 4; j++) { B.lo[j] = j < M.d ? -r : 0; B.hi[j] = j < M.d ? r : 0; }
  // Boxes still to do. The first million are taken with the highest bound first, which soon finds a person above a limit that
  // is too low; later the last one added is taken first, which keeps the list short. The order does not affect a PASS.
  const double SORTED = 1e6; B.bound = 1; std::vector<Box> todo(1, B);
  while (!todo.empty()) {
    if (boxes >= max_boxes) { verdict = "NO VERDICT"; break; }
    if (std::fmod(++boxes, 1e6) == 0) checkUserInterrupt();
    if (boxes <= SORTED) std::pop_heap(todo.begin(), todo.end(), lower);
    B = todo.back(); todo.pop_back();
    if (nearest(M, B) > r2 * (1 + MARGIN)) continue;             // wholly outside the region
    Score Up = score(M, B, true);
    double bound = chance(Up, score(M, B, false), drop, confirmed);
    if (bound <= limit - MARGIN) {                               // accepted: by the lemma, nobody in the box is above the limit
      largest_bound = std::max(largest_bound, bound);
      for (int n = 0; n < people.nrow(); n++) {
        bool in = true; for (int j = 0; j < M.d; j++) in = in && B.lo[j] <= people(n, j) && people(n, j) <= B.hi[j];
        if (in) held[n] = 1;
      }
      continue;
    }
    // Not accepted. Look at one person: the middle of the box, moved onto the edge of the region if it lies outside.
    Box P; for (int j = 0; j < 4; j++) P.lo[j] = (B.lo[j] + B.hi[j]) / 2;
    double q = distance(M, P.lo);
    for (int j = 0; j < 4; j++) P.hi[j] = P.lo[j] *= q > r2 ? std::sqrt(r2 / q) * (1 - MARGIN) : 1;
    Score S = score(M, P, true); double rate = chance(S, S, drop, confirmed);
    if (rate > highest) { highest = rate; person = NumericVector(P.lo, P.lo + M.d); }
    if (highest > limit + MARGIN) { verdict = "FAIL"; break; }
    int j = widest(M, B); double middle = (B.lo[j] + B.hi[j]) / 2;
    Box Left = B, Right = B; Left.hi[j] = Right.lo[j] = middle;   // the halves share the same number, so no gap opens
    Left.bound = Right.bound = bound;
    for (const Box& half : {Left, Right}) { todo.push_back(half); if (boxes < SORTED) std::push_heap(todo.begin(), todo.end(), lower); }
  }
  return List::create(_["verdict"] = verdict, _["boxes"] = boxes, _["largest_bound"] = largest_bound, _["highest"] = highest, _["person"] = person, _["held"] = held);
}

// For the tests: the bound of one box and its smallest q.
// [[Rcpp::export]]
NumericVector one_box(List model, NumericVector lo, NumericVector hi, int drop, bool confirmed) {
  Model M(model); Box B; for (int j = 0; j < 4; j++) { B.lo[j] = j < M.d ? lo[j] : 0; B.hi[j] = j < M.d ? hi[j] : 0; }
  Score Up = score(M, B, true);
  return NumericVector::create(chance(Up, score(M, B, false), drop, confirmed), nearest(M, B));
}
