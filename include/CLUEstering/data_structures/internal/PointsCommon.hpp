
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
#include <type_traits>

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

  // Split
  template <typename T>
  requires (template_of(^^T) == ^^std::vector || template_of(^^T) == ^^std::array || template_of(^^T) ==  ^^std::span)
  struct SplitArray {
    struct type;
    consteval {
      std::vector<std::meta::info> subarrays;

    }
  }

  // Put a member type into a span type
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

  template<bool Const>
  consteval auto transform_to_ref(std::meta::info member) -> std::meta::info {
    auto type = type_of(member);
    std::meta::info new_type;

    if (has_template_arguments(type) && template_of(type) == ^^std::array) {
      auto templ_args = template_arguments_of(type);
      new_type = Const ? substitute(^^std::span, { add_const(templ_args[0]), templ_args[1] })
                       : substit ute(^^std::span, templ_args);
    } else {
      Const ? (new_type = (add_lvalue_reference(add_const(type)))) : (new_type = add_lvalue_reference(type));
    }
    return data_member_spec(new_type, { .name = identifier_of(member) });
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

template <std::size_t Ndim, std::floating_point TElement = float, typename Layout = layout::SoA>
struct PointsView {
private:
  using element_type = TElement;
  using value_type = std::remove_cv_t<TElement>;

  struct MemberList {
    std::array<element_type, Ndim> coords;
    element_type weight;
    int cluster_index;
    std::int32_t is_seed;
    value_type rho;
    value_type delta;
    std::int32_t nearest_higher;+
    std::array<const element_type, Ndim> sigmas;
    const element_type density_uncertainty;
    const std::uint32_t tags;
  };

  // Partitions the members into different arrays according to the specified layout.
  // e.g., for SoA layout, each member is stored in its own array.
  //       for AoS layout, all members are stored consecutively in the same array.
  struct Partitions;
  consteval {
    define_aggregate(^^Partitions, internal::get_member_specs(^^MemberList, internal::transform_to_span));
  }

  struct MembersRef;
  consteval {
    define_aggregate(^^MembersRef, internal::get_member_specs(^^MemberList, internal::transform_to_ref<false>));
  }

  struct MembersConstRef;
  consteval {
    define_aggregate(^^MembersConstRef, internal::get_member_specs(^^MemberList, internal::transform_to_ref<true>));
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

  ALPAKA_FN_HOST_ACC MembersRef operator[](int index) {
    if (index == -1)
      return clue::nostd::make_array<value_type, Ndim + 1>(std::numeric_limits<value_type>::max());

    return [&]<size_t... Is>(std::index_sequence<Is...>) constexpr -> MembersRef {
      constexpr auto partitions = nsdms(^^Partitions);
      return MembersRef{ m.[: partitions :][Is][index]... };
    }(std::make_index_sequence<nsdms(^^MembersRef).size()>());
  }

  ALPAKA_FN_HOST_ACC MembersConstRef operator[](int index) const {
    if (index == -1)
      return clue::nostd::make_array<value_type, Ndim + 1>(std::numeric_limits<value_type>::max());

    return [&]<size_t... Is>(std::index_sequence<Is...>) constexpr -> MembersRef {
      constexpr auto partitions = nsdms(^^Partitions);
      return MembersRef{ m.[: partitions :][Is][index]... };
    }(std::make_index_sequence<nsdms(^^MembersRef).size()>());
  }

  ALPAKA_FN_HOST_ACC auto coords_w(int index) const {
    std::array<value_type, Ndim + 1> point;
    meta::apply<Ndim>([&]<std::size_t Dim>() -> void { point[Dim] = m.coords[Dim][index]; });
    point[Ndim] = m.weight[index];
    return point;
  }
};

// TODO: implement for better cache use
template <std::size_t Ndim>
int32_t computeAlignSoASize(int32_t n_points);

CLUE_NAMESPACE_END
