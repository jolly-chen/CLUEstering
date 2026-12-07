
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

#if defined(__cpp_impl_reflection)
#define CLUE_ENABLE_REFLECTION
#include "struct_splitter.h"
#include "utils.h"

namespace layout {
  struct SoA {};
  struct AoS {};
  struct CoordsWeightAoS {};  // SoAoS preset: {x0, xN-1, weight} interleaved, rest SoA
}  // namespace layout

#ifndef CLUE_POINTS_LAYOUT
#define CLUE_POINTS_LAYOUT ::clue::layout::SoA
#endif
#endif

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

  // Put a member type into a span type.
  // Array members are transformed into an array of spans, such that each element form a different partition. 
  consteval auto transform_to_span(std::meta::info member) -> std::meta::info {
    auto type = type_of(member);
    if (has_template_arguments(type) && template_of(type) == ^^std::array) {
      auto arr_templ_args = template_arguments_of(type);
      return data_member_spec(
        substitute(^^std::array, { substitute(^^std::span, { arr_templ_args[0] }), arr_templ_args[1]}),
        { .name = identifier_of(member) });
    } else {
      return data_member_spec(substitute(^^std::span, { type }), { .name = identifier_of(member) });
    }
  }

  // Reference to the elements of an array member of a single point, e.g. its coordinates.
  // The elements live in different partitions 
  // (e.g. one array each for all elements of coords[0], coords[1], ... with SoA), so
  // each one has its own base pointer. The element is only indexed when it is accessed, so the
  // partitions that have not been allocated (e.g. the sigmas of some dimensions) are never
  // indexed if they are not accessed.
  template <typename T, std::size_t N>
  struct ref_array {
    std::array<T*, N> bases;
    std::int32_t index;

    ALPAKA_FN_HOST_ACC constexpr T& operator[](std::size_t dim) const {
      assert(bases[dim] != nullptr && "This element of the array member has not been allocated");
      return bases[dim][index];
    }
    ALPAKA_FN_HOST_ACC static constexpr std::size_t size() { return N; }

    ALPAKA_FN_HOST_ACC constexpr operator ref_array<const T, N>() const
      requires(!std::is_const_v<T>)
    {
      ref_array<const T, N> const_ref{.bases = {}, .index = index};
      for (std::size_t i = 0; i < N; ++i)
        const_ref.bases[i] = bases[i];
      return const_ref;
    }
  };

  // Returns the reference to the element at `index` of a partition, which must be allocated.
  template <typename T>
  ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC constexpr T& element_ref(std::span<T> partition,
                                                               std::int32_t index) {
    return partition.at(index);
  }
  template <typename T, std::size_t N>
  ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC constexpr ref_array<T, N> element_ref(
      const std::array<std::span<T>, N>& partitions, std::int32_t index) {
    ref_array<T, N> ref{.bases = {}, .index = index};
    for (std::size_t i = 0; i < N; ++i)
      ref.bases[i] = partitions[i].data();
    return ref;
  }

  // Name of a member usable as a template argument, e.g. in `with<"rho">`. It only holds a
  // pointer to the static copy of the string, because string literals cannot be template
  // arguments themselves.
  struct member_name {
    const char* str;

    consteval member_name(const char* name)
        : str(std::define_static_string(std::string_view(name))) {}
    consteval operator std::string_view() const { return str; }
  };

  // Returns the data member of `type` called `name`, or fails the compilation if there is none
  consteval auto find_member(std::meta::info type, std::string_view name) -> std::meta::info {
    for (auto member : nsdms(type)) {
      if (identifier_of(member) == name)
        return member;
    }
    throw "There is no member with this name in the points";
  }

  // Returns the data members of `type` with the same names as the data members of `like`
  consteval auto find_members_like(std::meta::info type, std::meta::info like)
      -> std::vector<std::meta::info> {
    std::vector<std::meta::info> members;
    for (auto member : nsdms(like))
      members.push_back(find_member(type, identifier_of(member)));
    return members;
  }

  // Annotation for the members of a view that may not be allocated, e.g. `[[=optional]]`
  struct optional_member_t {};
  inline constexpr optional_member_t optional{};

  consteval bool has_annotation(std::meta::info member, std::meta::info annotation) {
    for (auto anno : annotations_of(member)) {
      if (remove_const(type_of(anno)) == annotation)
        return true;
    }
    return false;
  }

  consteval bool is_optional(std::meta::info member) {
    return has_annotation(member, ^^optional_member_t);
  }

  consteval bool is_std_array(std::meta::info type) {
    type = remove_cvref(type);
    return has_template_arguments(type) && template_of(type) == ^^std::array;
  }

  // Put a member type into a reference type, or into a ref_array for array members
  template <bool Const>
  consteval auto transform_to_ref(std::meta::info member) -> std::meta::info {
    auto type = type_of(member);
    std::meta::info new_type;

    if (is_std_array(type)) {
      auto templ_args = template_arguments_of(type);
      auto element = Const ? add_const(templ_args[0]) : templ_args[0];
      new_type = substitute(^^ref_array, {element, templ_args[1]});
    } else {
      new_type = add_lvalue_reference(Const ? add_const(type) : type);
    }
    return data_member_spec(new_type, {.name = identifier_of(member)});
  }

  template <typename TransformFunc>
  consteval auto get_member_specs(std::meta::info member_list, TransformFunc f) ->  std::vector<std::meta::info> {
    std::vector<std::meta::info> member_specs;
    for (auto m : nsdms(member_list)) {
      member_specs.push_back(f(m));
    }

    return member_specs;
  }
}  // namespace internal

/// @brief Tag requesting optional members of the points in PointsView::operator[], e.g.
/// `points[i, with<"rho", "nearest_higher">].rho`
template <internal::member_name... Names>
struct with_t {};
template <internal::member_name... Names>
inline constexpr with_t<Names...> with{};

template <std::size_t Ndim, std::floating_point TElement = float, typename Layout = layout::SoA>
struct PointsView {
private:
  using element_type = TElement;
  using value_type = std::remove_cv_t<TElement>;

  // The members marked as optional are not always allocated (e.g. the clustering details on the
  // host, or the sigmas, density uncertainties and tags if they are not set), the others always
  // are. The optional members are only accessible per point if they are requested with `with`.
  struct MemberList {
    std::array<element_type, Ndim> coords;
    element_type weight;
    int cluster_index;
    [[= internal::optional]] std::int32_t is_seed;
    [[= internal::optional]] value_type rho;
    [[= internal::optional]] value_type delta;
    [[= internal::optional]] std::int32_t nearest_higher;
    [[= internal::optional]] std::array<const element_type, Ndim> sigmas;
    [[= internal::optional]] const element_type density_uncertainty;
    [[= internal::optional]] const std::uint32_t tags;
  };

  // Partitions the members into different arrays according to the specified layout.
  // e.g., for SoA layout, each member is stored in its own array.
  //       for AoS layout, all members are stored consecutively in the same array.
  struct Partitions;
  consteval {
    define_aggregate(^^Partitions, internal::get_member_specs(^^MemberList, internal::transform_to_span));
  }

  // References to the members of a point: all the members that are always allocated, and the
  // optional members in Names. Defined once for every combination of Const and Names in use.
  template <bool Const, internal::member_name... Names>
  struct MembersRef {
    struct type;
    consteval {
      (void)(internal::find_member(^^MemberList, Names), ...);  // fails for unknown names
      std::vector<std::meta::info> specs;
      for (auto member : nsdms(^^MemberList)) {
        if (internal::is_optional(member) && !((identifier_of(member) == Names) || ...))
          continue;
        specs.push_back(internal::transform_to_ref<Const>(member));
      }
      define_aggregate(^^type, specs);
    }
  };

  // Returns the references to the members of the point at `index`, built by splicing the
  // partitions with the names of the members of TRef.
  // The lambda and the element_ref functions are forced inline, see element_ref.
  template <typename TRef>
  ALPAKA_FN_INLINE ALPAKA_FN_HOST_ACC TRef make_ref(std::int32_t index) const {
    return [&]<std::size_t... Is>(std::index_sequence<Is...>) __attribute__((always_inline))
               -> TRef {
      constexpr auto partitions =
          std::define_static_array(internal::find_members_like(^^Partitions, ^^TRef));
      return TRef{internal::element_ref(m.[:partitions[Is]:], index)...};
    }(std::make_index_sequence<nsdms(^^TRef).size()>{});
  }

  // Returns whether the member called Name is allocated. The array members are checked per
  // element when they are accessed, because e.g. the sigmas can be set only for some dimensions.
  template <internal::member_name Name>
  ALPAKA_FN_HOST_ACC bool is_allocated() const {
    constexpr std::meta::info partition = internal::find_member(^^Partitions, Name);
    if constexpr (internal::is_std_array(type_of(partition)))
      return true;
    else
      return m.[:partition:].data() != nullptr;
  }

  // std::array<std::span<element_type>, Ndim> m_coords;
  // std::span<element_type> m_weight;
  // std::span<int> m_cluster_index;
  // std::span<std::int32_t> m_is_seed;
  // std::span<value_type> m_rho;
  // std::span<value_type> m_delta;
  // std::span<std::int32_t> m_nearest_higher;
  // std::array<std::span<const element_type>, Ndim> m_sigmas;
  // std::span<const element_type> m_density_uncertainty;
  // std::span<const std::uint32_t> m_tags;

  // std::array<element_type*, Ndim> m_coords;
  // element_type* m_weight;
  // std::int32_t* m_cluster_index;
  // std::int32_t* m_is_seed;
  // value_type* m_rho;
  // std::int32_t* m_nearest_higher;
  // value_type* m_delta;
  // std::array<const element_type*, Ndim> m_sigmas;
  // const element_type* m_density_uncertainty;
  // const std::uint32_t* m_tags;
  // std::int32_t m_n;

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
