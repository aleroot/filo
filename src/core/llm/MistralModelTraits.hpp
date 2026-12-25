#pragma once

/**
 * @file MistralModelTraits.hpp
 * @brief What the Mistral API takes for each model Filo knows by id.
 *
 * Mirrors mistral-vibe 3.2.9's known-models table
 * (completion_profile/known_models.py): which `reasoning_effort` levels a
 * model takes, whether `none` turns its reasoning off, whether it picks its
 * own sampling, and how many images one request may hold. A model the table
 * lacks has unknown traits: Filo then sends no effort and keeps the API's
 * defaults, as Vibe does for a model with unknown reasoning.
 */

#include "ReasoningCapabilities.hpp"

#include <cstddef>
#include <optional>
#include <span>
#include <string_view>

namespace core::llm {

struct MistralModelTraits {
    /// `reasoning_effort` values the model takes, lowest first. Empty: the
    /// model does not reason and rejects every effort.
    std::span<const std::string_view> efforts;
    /// `reasoning_effort: "none"` stops the model reasoning.
    bool can_turn_off = false;
    /// The model chooses its own temperature and top_p; sending either is
    /// at best ignored (Vibe's picks_own_sampling).
    bool picks_own_sampling = false;
    /// Most images the API takes in one request for this model.
    std::size_t max_images = 8;

    [[nodiscard]] bool reasons() const noexcept { return !efforts.empty(); }
};

/// The model's traits, matched case-insensitively on the id after its last
/// `/`; nullopt for a model Filo does not know.
[[nodiscard]] std::optional<MistralModelTraits> find_mistral_model_traits(
    std::string_view model) noexcept;

[[nodiscard]] ReasoningCapabilities mistral_reasoning_capabilities(
    std::string_view model) noexcept;

/// The `reasoning_effort` value to send for Filo's `effort` selection, or
/// empty to leave the field out. An empty selection means the model's
/// default, `high` (Vibe's default thinking level). Off goes out as `none`
/// where the model can stop and as its lowest level where it cannot; a level
/// the model lacks rounds down to the nearest one it has, else up to its
/// lowest.
[[nodiscard]] std::string_view mistral_wire_effort(
    std::string_view model, std::string_view effort);

/// Images one request may carry for `model`: the model's own count, or 8,
/// the smallest every Mistral model takes, for a model Filo does not know.
[[nodiscard]] std::size_t mistral_max_request_images(std::string_view model) noexcept;

} // namespace core::llm
