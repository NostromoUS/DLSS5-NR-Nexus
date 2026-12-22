/* Copyright (C) 2026. SPDX-License-Identifier: MIT */
#pragma once

namespace renodx::addons::dlss5::temporal_backend {

// Shared by VFG's graphics pass and the DX12 presentation compute pass.
// Match v6_color.hlsli's BT.2087 matrices and ST.2084 transfer.
inline constexpr char kScRgbShader[] = R"(
Texture2D<float4> source_texture : register(t0);

static const float M1 = 0.1593017578125;
static const float M2 = 78.84375;
static const float C1 = 0.8359375;
static const float C2 = 18.8515625;
static const float C3 = 18.6875;
static const float SCRGB_TO_PQ_LINEAR = 80.0 / 10000.0;

static const float3x3 BT709_TO_BT2020 = float3x3(
  0.6274040, 0.3292820, 0.0433136,
  0.0690970, 0.9195400, 0.0113612,
  0.0163916, 0.0880132, 0.8955950);
static const float3x3 BT2020_TO_BT709 = float3x3(
   1.6604910, -0.5876411, -0.0728499,
  -0.1245505,  1.1328999, -0.0083494,
  -0.0181508, -0.1005789,  1.1187297);

#ifndef SCRGB_COMPUTE
float4 VS(uint index : SV_VertexID) : SV_Position {
  return float4(float2((index << 1) & 2, index & 2) * float2(2, -2) + float2(-1, 1), 0, 1);
}
#endif

float4 EncodeHdr10(float4 scene) {
  // Clamp in BT.2020. In-gamut colors can have negative scRGB components.
  const float3 linear_2020 = saturate(mul(BT709_TO_BT2020, scene.rgb) * SCRGB_TO_PQ_LINEAR);
  const float3 x = pow(linear_2020, M1);
  return float4(pow((C1 + C2 * x) / (1.0 + C3 * x), M2), scene.a);
}

#ifdef SCRGB_COMPUTE
RWTexture2D<float4> output_color : register(u0);

[numthreads(8, 8, 1)]
void main(uint3 p : SV_DispatchThreadID) {
  uint w, h;
  output_color.GetDimensions(w, h);
  if (p.x >= w || p.y >= h) return;
  float4 scene = source_texture.Load(int3(p.xy, 0));
  scene.rgb = isfinite(scene.rgb) ? scene.rgb : 0;
  output_color[p.xy] = EncodeHdr10(scene);
}
#else
float4 Pack(float4 position : SV_Position) : SV_Target {
  return EncodeHdr10(source_texture.Load(int3(int2(position.xy), 0)));
}

float4 Unpack(float4 position : SV_Position) : SV_Target {
  const float4 packed = source_texture.Load(int3(int2(position.xy), 0));
  const float3 x = pow(packed.rgb, 1.0 / M2);
  const float3 linear_2020 = pow(max(x - C1, 0.0) / (C2 - C3 * x), 1.0 / M1);
  return float4(mul(BT2020_TO_BT709, linear_2020) / SCRGB_TO_PQ_LINEAR, packed.a);
}
#endif
)";

}  // namespace renodx::addons::dlss5::temporal_backend
