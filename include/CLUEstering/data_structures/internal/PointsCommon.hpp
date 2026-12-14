
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include "CLUEstering/internal/alpaka/buffer.hpp"
#include "CLUEstering/detail/concepts.hpp"
#include "CLUEstering/detail/make_array.hpp"
#include "CLUEstering/internal/meta/apply.hpp"
#include <array>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <ranges>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include "struct_splitter.h"
#include "utils.h"

namespace ss = struct_splitter;

CLUE_NAMESPACE_BEGIN

namespace internal {

  template <typename TPoints>
  struct points_interface {
    ALPAKA_FN_HOST auto size() const { return static_cast<const TPoints*>(this)->m_size; }

    ALPAKA_FN_HOST auto coords(std::size_t dim) const {
      if (dim >= TPoints::Ndim_) {
        throw std::out_of_range("Dimension out of range in call to coords.");
      }
      auto& view = static_cast<const TPoints*>(this)->m_view;
      return view.coords()[dim];
    }
    ALPAKA_FN_HOST auto coords(std::size_t dim)
      requires std::same_as<typename TPoints::element_type,
                            std::remove_cv_t<typename TPoints::element_type>>
    {
      if (dim >= TPoints::Ndim_) {
        throw std::out_of_range("Dimension out of range in call to coords.");
      }
      auto& view = static_cast<TPoints*>(this)->m_view;
      return view.coords()[dim];
    }

    ALPAKA_FN_HOST auto weights() const {
      auto& view = static_cast<const TPoints*>(this)->m_view;
      return view.weights();
    }
    ALPAKA_FN_HOST auto weights()
      requires std::same_as<typename TPoints::element_type,
                            std::remove_cv_t<typename TPoints::element_type>>
    {
      auto& view = static_cast<TPoints*>(this)->m_view;
      return view.weights();
    }

    ALPAKA_FN_HOST auto clusterIndexes() const {
      assert(static_cast<const TPoints&>(*this).m_clustered &&
             "The points have not been clustered yet, so the cluster indexes cannot be accessed");
      auto& view = static_cast<const TPoints*>(this)->m_view;
      return view.cluster_index();
    }

    ALPAKA_FN_HOST auto clustered() const { return static_cast<const TPoints&>(*this).m_clustered; }

    static void mark_clustered(TPoints& points) { points.m_clustered = true; }

    static auto& uncertainty_buffer(TPoints& points)
      requires requires { points.m_uncertainty_buffer; }
    {
      return points.m_uncertainty_buffer;
    }

    /// @brief Returns the device buffers owning the sigma arrays
    static auto& sigma_buffers(TPoints& points)
      requires requires { points.m_sigma_buffers; }
    {
      return points.m_sigma_buffers;
    }

    /// @brief Returns the device buffer owning the tags array
    static auto& tags_buffer(TPoints& points)
      requires requires { points.m_tags_buffer; }
    {
      return points.m_tags_buffer;
    }

    /// @brief Returns the device buffer owning the delta array
    static auto& delta_buffer(TPoints& points)
      requires requires { points.m_delta_buffer; }
    {
      return points.m_delta_buffer;
    }

    ALPAKA_FN_HOST const auto& view() const { return static_cast<const TPoints*>(this)->m_view; }
    ALPAKA_FN_HOST auto& view() { return static_cast<TPoints*>(this)->m_view; }
  };

  // Name of a member usable as a template argument, e.g. in `with<"rho">`. It only holds a
  // pointer to the static copy of the string, because string literals cannot be template
  // arguments themselves.
  struct member_name {
    const char* str;

    consteval member_name(const char* name)
        : str(std::define_static_string(std::string_view(name))) {}
    consteval operator std::string_view() const { return str; }
  };

  // Annotation for the members of a view that may not be allocated, e.g. `[[=optional]]`
  struct optional_member_t {};
  inline constexpr optional_member_t optional{};

  consteval bool is_optional(std::meta::info member) {
    return ss::has_annotation(member, ^^optional_member_t);
  }

  // Put a member type into a reference type, or into a rmpp::ref_array for array members. The
  // ref_array holds a pointer per element, because the elements may be in different partitions.
  template <bool Const>
  consteval auto transform_to_ref(std::meta::info member) -> std::meta::info {
    auto type = type_of(member);
    std::meta::info new_type;

    if (ss::is_std_array(type)) {
      auto templ_args = template_arguments_of(type);
      auto element = Const ? add_const(templ_args[0]) : templ_args[0];
      new_type = substitute(^^rmpp::ref_array, {element, templ_args[1]});
    } else {
      new_type = add_lvalue_reference(Const ? add_const(type) : type);
    }
    return new_type;
  }
}  // namespace internal

/// @brief Tag requesting optional members of the points in PointsView::operator[], e.g.
/// `points[i, with<"rho", "nearest_higher">].rho`
template <internal::member_name... Names>
struct with_t {};
template <internal::member_name... Names>
inline constexpr with_t<Names...> with{};

// The members marked as optional are not always allocated (e.g. the clustering details on the
// host, or the sigmas, density uncertainties and tags if they are not set), the others always
// are. The optional members are only accessible per point if they are requested with `with`.
template<typename element_type, typename value_type, size_t Ndim>
struct MemberList {
  [[= rmpp::flatten]] std::array<element_type, Ndim> coords;
  element_type weight;
  int cluster_index;
  [[= internal::optional]] std::int32_t is_seed;
  [[= internal::optional]] value_type rho;
  [[= internal::optional]] value_type delta;
  [[= internal::optional]] std::int32_t nearest_higher;
  [[= internal::optional, = rmpp::flatten]] std::array<const element_type, Ndim> sigmas;
  [[= internal::optional]] const element_type density_uncertainty;
  [[= internal::optional]] const std::uint32_t tags;
};

namespace layout {
  struct SoA {  // one partition per leaf
    static consteval std::meta::info ops(std::meta::info members) {
      std::vector<std::vector<int>> g;
      for (int i = 0; i < static_cast<int>(ss::detail::leaf_count(members)); ++i) g.push_back({i});
      return struct_splitter::make_layout(g);
    }
  };
  struct AoS {  // all leaves in a single partition
    static consteval std::meta::info ops(std::meta::info members) {
      std::vector<int> all(ss::detail::leaf_count(members));
      std::iota(all.begin(), all.end(), 0);
      return struct_splitter::make_layout({all});
    }
  };
} // namespace layout

#ifndef CLUE_POINTS_LAYOUT
#define CLUE_POINTS_LAYOUT ::clue::layout::SoA
#endif

template <std::size_t Ndim, std::floating_point TElement = float, typename Layout = CLUE_POINTS_LAYOUT>
struct PointsView {
private:
  using element_type = TElement;
  using value_type = std::remove_cv_t<TElement>;
  using Members = MemberList<element_type, value_type, Ndim>;

  // The partition types, Sub<member indices...>.
  // Each Sub type stores values of a subset of the leaves of Members, e.g.,
  //    struct Sub<0, 4> { element_type coords_0; value_type rho; };
  template <size_t... Is>
  struct Sub;

  // Partitions the members into different arrays according to the specified layout.
  // e.g., for SoA layout, each member is stored in its own array.
  //       struct Partitions {
  //          std::span<Sub<0>> p0;
  //          std::span<Sub<1>> p1;
  //          ...
  //       };
  // e.g., for AoS layout, all members are stored consecutively in the same array.
  //       struct Partitions { std::span<Sub<0, 1, 2, ...>> p012... ; };
  //
  struct Partitions;
  consteval {
    std::vector<std::meta::info> partitions;
    template for (constexpr auto group : [: Layout::ops(^^Members) :]) {
      auto partition_type = ss::detail::do_split(^^Members, ^^Sub, [: group :]);
      partitions.push_back(data_member_spec(
        substitute(^^std::span, { partition_type }),
                   { .name = std::string("p") + ss::detail::get_grouping_string([: group :]) }));
    }

    define_aggregate(^^Partitions, partitions);
  }


  // Returns whether the PointsView has a data member called `name`
  static consteval bool has_member(std::string_view name) {
    for (auto member : rmpp::nsdms(^^Members)) {
      if (identifier_of(member) == name)
      return true;
    }
    return false;
  }

  // References to the members of a point: all the members that are always allocated, and the
  // optional members in Names. Defined once for every combination of Const and Names in use.
  template <bool Const, internal::member_name... Names>
  struct MembersRef {
    static_assert((has_member(Names) && ...),
                  "with<...> requested a member that does not exist in the points");

    struct type;
    consteval {
      std::vector<std::meta::info> specs;
      for (auto member : rmpp::nsdms(^^Members)) {
        if (internal::is_optional(member) && !((identifier_of(member) == Names) || ...))
          continue;
        // The same name and [[= flatten]] annotation as in Members give the same leaf names, which
        // is how ss::detail::find_in_partitions finds the leaves of a type in the partitions.
        specs.push_back(data_member_spec(
            internal::transform_to_ref<Const>(member),
            {.name = identifier_of(member), .annotations = annotations_of(member)}));
      }
      define_aggregate(^^type, specs);
    }
  };

  // Pointer to leaf L (see ss::detail::get_leaves) of TRef in the point at `index`, or null if its
  // partition has not been allocated, e.g. the sigmas of some dimensions. This is why
  // ss::detail::make_proxy_ref is not used: its leaf_ref would index the null span.
  template <typename TRef, std::size_t L>
  ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC auto* leaf_ptr(std::int32_t index) const {
    constexpr auto location = ss::detail::find_in_partitions(^^TRef, ^^Partitions)[L];
    constexpr auto partition = ss::nsdms(^^Partitions)[location.first];
    constexpr auto member = ss::nsdms(ss::detail::get_partition_type(partition))[location.second];
    const auto& span = m.[:partition:];
    return span.data() ? &span[index].[:member:] : nullptr;
  }

  // Initializer of member I of TRef: a reference to its leaf, or for an array member, a ref_array
  // of the pointers to its element leaves.
  template <typename TRef, std::size_t I>
  ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC decltype(auto) member_ref(std::int32_t index) const {
    constexpr auto member = ss::nsdms(^^TRef)[I];
    constexpr auto first = ss::detail::first_leaf(^^TRef, member);
    using R = [:type_of(member):];
    if constexpr (std::is_lvalue_reference_v<R>) {
      return R(*leaf_ptr<TRef, first>(index));
    } else {
      return [&]<std::size_t... Es>(std::index_sequence<Es...>) __attribute__((always_inline)) {
        return R{{leaf_ptr<TRef, first + Es>(index)...}};
      }(std::make_index_sequence<R::size()>{});
    }
  }

  // Returns the references to the members of the point at `index`.
  // The lambdas and helpers are forced inline so that the references compile down to direct
  // accesses to the partitions.
  template <typename TRef>
  ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC TRef make_ref(std::int32_t index) const {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) __attribute__((always_inline))
               -> TRef {
      return TRef{member_ref<TRef, Is>(index)...};
    }(std::make_index_sequence<ss::nsdms(^^TRef).size()>{});
  }

  // Returns whether the member called Name is allocated. The array members are checked per
  // element when they are accessed, because e.g. the sigmas can be set only for some dimensions.
  template <internal::member_name Name>
  ALPAKA_FN_HOST_ACC bool is_allocated() const {
    constexpr auto member = [] consteval {
      for (auto member : rmpp::nsdms(^^Members))
        if (identifier_of(member) == std::string_view(Name))
          return member;
      throw "is_allocated: not a member of the points";
    }();
    if constexpr (ss::is_std_array(type_of(member)))
      return true;
    else
      return m.[:ss::nsdms(^^Partitions)[ss::detail::find_in_partitions(^^Members, ^^Partitions)
                                              [ss::detail::first_leaf(^^Members, member)]
                                                  .first]:]
                 .data() != nullptr;
  }

public:
  Partitions m;
  std::int32_t m_n;

  ALPAKA_FN_HOST_ACC auto coords() const {
    std::array<std::span<const value_type>, Ndim> coord_spans;
    for (std::size_t dim = 0; dim < Ndim; ++dim) {
      coord_spans[dim] = std::span<const value_type>(m.coords[dim]);
    }
    return coord_spans;
  }
  ALPAKA_FN_HOST_ACC auto coords()
    requires std::same_as<element_type, value_type>
  {
    std::array<std::span<value_type>, Ndim> coord_spans;
    for (std::size_t dim = 0; dim < Ndim; ++dim) {
      coord_spans[dim] = std::span<value_type>(m.coords[dim]);
    }
    return coord_spans;
  }
  ALPAKA_FN_HOST_ACC auto weights() const { return std::span<const value_type>(m.weight); }
  ALPAKA_FN_HOST_ACC auto weights()
    requires std::same_as<element_type, value_type>
  {
    return m.weight;
  }
  ALPAKA_FN_HOST_ACC auto cluster_index() const {
    assert(m.cluster_index.data() != nullptr &&
           "The cluster indexes have not been allocated yet, so they cannot be accessed");
    return std::span<const int>(m.cluster_index);
  }
  ALPAKA_FN_HOST_ACC auto cluster_index() {
    assert(m.cluster_index.data() != nullptr &&
           "The cluster indexes have not been allocated yet, so they cannot be accessed");
    return m.cluster_index;
  }
  ALPAKA_FN_HOST_ACC auto is_seed() const {
    assert(m.is_seed.data() != nullptr &&
           "The is_seed array has not been allocated yet, so it cannot be accessed");
    return std::span<const std::int32_t>(m.is_seed);
  }
  ALPAKA_FN_HOST_ACC auto is_seed() {
    assert(m.is_seed.data() != nullptr &&
           "The is_seed array has not been allocated yet, so it cannot be accessed");
    return m.is_seed;
  }
  ALPAKA_FN_HOST_ACC auto rho() const {
    assert(m.rho.data() != nullptr &&
           "The rho array has not been allocated yet, so it cannot be accessed");
    return std::span<const value_type>(m.rho);
  }
  ALPAKA_FN_HOST_ACC auto rho() {
    assert(m.rho.data() != nullptr &&
           "The rho array has not been allocated yet, so it cannot be accessed");
    return m.rho;
  }
  ALPAKA_FN_HOST_ACC auto nearest_higher() const {
    assert(m.nearest_higher.data() != nullptr &&
           "The nearest_higher array has not been allocated yet, so it cannot be accessed");
    return std::span<const std::int32_t>(m.nearest_higher);
  }
  ALPAKA_FN_HOST_ACC auto nearest_higher() {
    assert(m.nearest_higher.data() != nullptr &&
           "The nearest_higher array has not been allocated yet, so it cannot be accessed");
    return m.nearest_higher;
  }

  /// @brief Returns whether the distance to the nearest higher is stored for each point
  ALPAKA_FN_HOST_ACC auto has_delta() const { return m.delta.data() != nullptr; }

  ALPAKA_FN_HOST_ACC auto delta() const {
    assert(m.delta.data() != nullptr &&
           "The delta array has not been allocated yet, so it cannot be accessed");
    return std::span<const value_type>(m.delta);
  }
  ALPAKA_FN_HOST_ACC auto delta() {
    assert(m.delta.data() != nullptr &&
           "The delta array has not been allocated yet, so it cannot be accessed");
    return m.delta;
  }

  ALPAKA_FN_HOST_ACC auto has_uncertainty() const {
    return m.density_uncertainty.data() != nullptr;
  }

  ALPAKA_FN_HOST_ACC auto density_uncertainty() const {
    assert(m.density_uncertainty.data() != nullptr &&
           "The density_uncertainty array has not been allocated yet, so it cannot be accessed");
    return std::span<const element_type>(m.density_uncertainty);
  }

  /// @brief Returns whether per-point sigma values are set for the given dimension
  ALPAKA_FN_HOST_ACC auto has_sigma(std::size_t dim) const {
    return m.sigmas[dim].data() != nullptr;
  }

  /// @brief Returns a read-only span of the per-point sigma values for the given dimension
  ALPAKA_FN_HOST_ACC auto sigma(std::size_t dim) const {
    assert(m.sigmas[dim].data() != nullptr &&
           "The sigma array for this dimension has not been allocated yet");
    return std::span<const element_type>(m.sigmas[dim]);
  }

  /// @brief Returns a read-only span of the tags for each point
  ALPAKA_FN_HOST_ACC auto tags() const {
    assert(m.tags.data() != nullptr &&
           "The tags array has not been allocated yet, so it cannot be accessed");
    return std::span<const std::uint32_t>(m.tags);
  }

  ALPAKA_FN_HOST_ACC auto has_tags() const { return m.tags.data() != nullptr; }

  ALPAKA_FN_HOST_ACC auto size() const { return m_n; }

  /// @brief Returns references to the members that are always allocated (coords, weight,
  /// cluster_index) of the point at `index`, e.g. `view[i].coords[dim]`, independently of the
  /// layout of the members
  ALPAKA_FN_HOST_ACC auto operator[](std::int32_t index) {
    return make_ref<typename MembersRef<false>::type>(index);
  }
  ALPAKA_FN_HOST_ACC auto operator[](std::int32_t index) const {
    return make_ref<typename MembersRef<true>::type>(index);
  }

  /// @brief Returns references to the members that are always allocated and to the requested
  /// optional members of the point at `index`, e.g. `view[i, with<"rho", "delta">].rho`
  /// @note The requested members must be allocated, which can be checked with the has_*
  /// functions. For the array members (sigmas), only the accessed elements must be allocated.
  template <internal::member_name... Names>
  ALPAKA_FN_HOST_ACC typename MembersRef<false, Names...>::type operator[](std::int32_t index,
                                                                         with_t<Names...>)
    pre((is_allocated<Names>() && ...) && "A requested member has not been allocated")
  {
    return make_ref<typename MembersRef<false, Names...>::type>(index);
  }
  template <internal::member_name... Names>
  ALPAKA_FN_HOST_ACC typename MembersRef<true, Names...>::type operator[](std::int32_t index,
                                                                         with_t<Names...>) const
    pre((is_allocated<Names>() && ...) && "A requested member has not been allocated")
  {
    return make_ref<typename MembersRef<true, Names...>::type>(index);
  }

  /// @brief Returns a copy of the coordinates and the weight of the point at `index`
  ALPAKA_FN_HOST_ACC auto coords_w(std::int32_t index) const {
    const auto point = (*this)[index];
    std::array<value_type, Ndim + 1> coords_weight;
    for (std::size_t dim = 0; dim < Ndim; ++dim)
      coords_weight[dim] = point.coords[dim];
    coords_weight[Ndim] = point.weight;
    return coords_weight;
  }
};

// TODO: implement for better cache use
template <std::size_t Ndim>
int32_t computeAlignSoASize(int32_t n_points);

CLUE_NAMESPACE_END


