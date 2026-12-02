#pragma once

enum class TrackingState {
    INITIALIZING,
    TRACKING,
    LOST
};

inline const char* trackingStateName(TrackingState state) {
    switch (state) {
        case TrackingState::INITIALIZING: return "Initializing";
        case TrackingState::TRACKING: return "Tracking";
        case TrackingState::LOST: return "Lost";
    }
    return "Unknown";
}
