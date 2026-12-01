
#pragma once

#include "CLUEstering/internal/alpaka/config.hpp"
#include <cstddef>
#include <cstdint>
#include <concepts>
#include <span>
#include <stdexcept>
#include <tuple>

CLUE_NAMESPACE_BEGIN
namespace soa::device {

  template <std::size_t Ndim, std::floating_point TValue>
  inline auto computeLayoutSize(std::int32_t n_points) {
    if (n_points <= 0) {
      throw std::invalid_argument(
          "Number of points passed to PointsDevice constructor must be positive.");
    }
    return ((Ndim + 2) * sizeof(TValue) + 3 * sizeof(int)) * n_points;
  }

  template <std::size_t Ndim, std::floating_point TElement>
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* buffer,
                               std::int32_t n_points) {
    using value_type = std::remove_cv_t<TElement>;

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(
          reinterpret_cast<value_type*>(buffer + Dim * n_points * sizeof(value_type)), n_points);
    });
    view.m.weight = std::span(
        reinterpret_cast<value_type*>(buffer + Ndim * n_points * sizeof(value_type)), n_points);
    view.m.cluster_index = std::span(
        reinterpret_cast<int*>(buffer + (Ndim + 1) * n_points * sizeof(value_type)), n_points);
    view.m.is_seed = std::span(
        reinterpret_cast<int*>(buffer + n_points * ((Ndim + 1) * sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.rho =
        std::span(reinterpret_cast<value_type*>(
                      buffer + n_points * ((Ndim + 1) * sizeof(value_type) + 2 * sizeof(int))),
                  n_points);
    view.m.nearest_higher =
        std::span(reinterpret_cast<int*>(
                      buffer + n_points * ((Ndim + 2) * sizeof(value_type) + 2 * sizeof(int))),
                  n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }
  template <std::size_t Ndim, std::floating_point TElement>
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* alloc_buffer,
                               std::byte* buffer,
                               std::int32_t n_points) {
    using value_type = std::remove_cv_t<TElement>;

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(
          reinterpret_cast<value_type*>(buffer + Dim * n_points * sizeof(value_type)), n_points);
    });
    view.m.weight = std::span(
        reinterpret_cast<value_type*>(buffer + Ndim * n_points * sizeof(value_type)), n_points);
    view.m.cluster_index = std::span(
        reinterpret_cast<int*>(buffer + (Ndim + 1) * n_points * sizeof(value_type)), n_points);
    view.m.rho = std::span(reinterpret_cast<value_type*>(alloc_buffer), n_points);
    view.m.is_seed =
        std::span(reinterpret_cast<int*>(alloc_buffer + n_points * sizeof(value_type)), n_points);
    view.m.nearest_higher = std::span(
        reinterpret_cast<int*>(alloc_buffer + n_points * (sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }
  template <std::size_t Ndim, std::floating_point TElement>
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* alloc_buffer,
                               std::int32_t n_points,
                               std::span<TElement> coordinates,
                               std::span<TElement> weights,
                               std::span<int> output) {
    using value_type = std::remove_cv_t<TElement>;

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(coordinates.data() + Dim * n_points, n_points);
    });
    view.m.weight = std::span(weights.data(), n_points);
    view.m.cluster_index = std::span(output.data(), n_points);
    view.m.rho = std::span(reinterpret_cast<value_type*>(alloc_buffer), n_points);
    view.m.is_seed =
        std::span(reinterpret_cast<int*>(alloc_buffer + n_points * sizeof(value_type)), n_points);
    view.m.nearest_higher = std::span(
        reinterpret_cast<int*>(alloc_buffer + n_points * (sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }
  template <std::size_t Ndim, std::floating_point TElement>
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* alloc_buffer,
                               std::int32_t n_points,
                               std::span<TElement> input,
                               std::span<int> output) {
    using value_type = std::remove_cv_t<TElement>;

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(input.data() + Dim * n_points, n_points);
    });
    view.m.weight = std::span(input.data() + Ndim * n_points, n_points);
    view.m.cluster_index = std::span(output.data(), n_points);
    view.m.rho = std::span(reinterpret_cast<value_type*>(alloc_buffer), n_points);
    view.m.is_seed =
        std::span(reinterpret_cast<int*>(alloc_buffer + n_points * sizeof(value_type)), n_points);
    view.m.nearest_higher = std::span(
        reinterpret_cast<int*>(alloc_buffer + n_points * (sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }

  template <std::size_t Ndim, std::floating_point TElement>
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* alloc_buffer,
                               std::int32_t n_points,
                               TElement* coordinates,
                               TElement* weights,
                               int* output) {
    using value_type = std::remove_cv_t<TElement>;

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(coordinates + Dim * n_points, n_points);
    });
    view.m.weight = std::span(weights, n_points);
    view.m.cluster_index = std::span(output, n_points);
    view.m.rho = std::span(reinterpret_cast<value_type*>(alloc_buffer), n_points);
    view.m.is_seed =
        std::span(reinterpret_cast<int*>(alloc_buffer + n_points * sizeof(value_type)), n_points);
    view.m.nearest_higher = std::span(
        reinterpret_cast<int*>(alloc_buffer + n_points * (sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }
  template <std::size_t Ndim, std::floating_point TElement>
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* alloc_buffer,
                               std::int32_t n_points,
                               TElement* input,
                               int* output) {
    using value_type = std::remove_cv_t<TElement>;

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(input + Dim * n_points, n_points);
    });
    view.m.weight = std::span(input + Ndim * n_points, n_points);
    view.m.cluster_index = std::span(output, n_points);
    view.m.rho = std::span(reinterpret_cast<value_type*>(alloc_buffer), n_points);
    view.m.is_seed =
        std::span(reinterpret_cast<int*>(alloc_buffer + n_points * sizeof(value_type)), n_points);
    view.m.nearest_higher = std::span(
        reinterpret_cast<int*>(alloc_buffer + n_points * (sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }
  template <std::size_t Ndim, std::floating_point TElement, concepts::pointer... TBuffers>
    requires(sizeof...(TBuffers) == Ndim + 2 and Ndim > 1)
  inline void partitionLayoutView(PointsView<Ndim, TElement>& view,
                               std::byte* alloc_buffer,
                               std::int32_t n_points,
                               TBuffers... buffers) {
    using value_type = std::remove_cv_t<TElement>;
    auto buffers_tuple = std::make_tuple(buffers...);

    meta::apply<Ndim>([&]<std::size_t Dim>() {
      view.m.coords[Dim] = std::span(std::get<Dim>(buffers_tuple), n_points);
    });
    view.m.weight = std::span(std::get<Ndim>(buffers_tuple), n_points);
    view.m.cluster_index = std::span(std::get<Ndim + 1>(buffers_tuple), n_points);
    view.m.rho = std::span(reinterpret_cast<value_type*>(alloc_buffer), n_points);
    view.m.is_seed =
        std::span(reinterpret_cast<int*>(alloc_buffer + n_points * sizeof(value_type)), n_points);
    view.m.nearest_higher = std::span(
        reinterpret_cast<int*>(alloc_buffer + n_points * (sizeof(value_type) + sizeof(int))),
        n_points);
    view.m.sigmas.fill({});
    view.m.density_uncertainty = {};
    view.m.delta = {};
    view.m_n = n_points;
  }

}  // namespace soa::device
CLUE_NAMESPACE_END
