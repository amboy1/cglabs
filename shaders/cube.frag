#version 450

layout(location = 0) in vec3 fragPosition;
layout(location = 1) in vec3 fragNormal;
layout(location = 2) in vec2 fragTexCoord;
layout(location = 3) in vec4 fragPosLightSpace;

layout(location = 0) out vec4 outColor;

struct PointLight {
    vec4 position;
    vec4 color;
};

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 color;
    vec4 angles;
};

// Set 0: Scene Uniforms & Light SSBOs & Shadow Map
layout (std140, set = 0, binding = 0) uniform SceneUniforms {
    mat4 view_projection;
    mat4 light_space_matrix;
    vec3 camera_position;
    vec3 directional_light_direction;
    vec3 directional_light_color;
    vec3 ambient_light;
    uint point_light_count;
    uint spot_light_count;
    float shadow_bias_constant;
    float shadow_bias_slope;
    int shadow_mode; // 0 = Directional, 1 = Spotlight
    float _pad[3];
} scene_uniforms;

layout (std430, set = 0, binding = 1) readonly buffer PointLights {
    PointLight point_lights[];
};

layout (std430, set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight spot_lights[];
};

// Теневая карта с сэмплером сравнения глубины (VkSampler compareOp <)
layout (set = 0, binding = 3) uniform sampler2DShadow shadowMap;

// Set 1: Dynamic Model Uniform + Текстурные карты (Albedo, Specular, Emissive)
layout (std140, set = 1, binding = 0) uniform ModelUniform {
    mat4 model;
    vec3 albedo;
    vec3 specular;
    float alpha;
} model_uniforms;

layout (set = 1, binding = 1) uniform sampler2D texAlbedo;
layout (set = 1, binding = 2) uniform sampler2D texSpecular;
layout (set = 1, binding = 3) uniform sampler2D texEmissive;

// Push Constants для контроля нетривиального сэмплирования
layout(std140, push_constant) uniform PushConstants {
    int enable_special_sampling; // 1 = включено, 0 = обычное
    float time;
} push_consts;

// Функция вычисления коэффициента затенения (1.0 = полностью освещено, 0.0 = в тени)
float calculateShadow(vec4 lightSpacePos, vec3 N, vec3 L) {
    // Перспективное деление в координаты NDC
    vec3 projCoords = lightSpacePos.xyz / lightSpacePos.w;

    // Преобразование XY из [-1, 1] в [0, 1] для выборки текстуры
    vec2 shadowCoord = projCoords.xy * 0.5 + 0.5;
    float currentDepth = projCoords.z;

    // Вне фрустума источника света затенения нет
    if (currentDepth > 1.0 || currentDepth < 0.0 ||
        shadowCoord.x < 0.0 || shadowCoord.x > 1.0 ||
        shadowCoord.y < 0.0 || shadowCoord.y > 1.0) {
        return 1.0;
    }

    // Если грань повернута от света (cosTheta <= 0), свет на нее не падает
    float cosTheta = dot(N, L);
    if (cosTheta <= 0.0) {
        return 0.0;
    }

    // Адаптивный сдвиг глубины (depth bias) для борьбы с shadow acne
    float bias = max(scene_uniforms.shadow_bias_slope * (1.0 - cosTheta), scene_uniforms.shadow_bias_constant);

    // PCF (Percentage-Closer Filtering) 3x3 с аппаратным сравнением sampler2DShadow
    float shadow = 0.0;
    vec2 texelSize = 1.0 / textureSize(shadowMap, 0);
    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            vec2 offset = vec2(x, y) * texelSize;
            shadow += texture(shadowMap, vec3(shadowCoord + offset, currentDepth - bias));
        }
    }
    shadow /= 9.0;
    return shadow;
}

void main() {
    vec3 N = normalize(fragNormal);
    vec3 V = normalize(scene_uniforms.camera_position - fragPosition);

    // Выборка и модуляция текстурных координат
    vec3 albedoTexColor;
    if (push_consts.enable_special_sampling == 1) {
        float t = push_consts.time;
        vec2 uvWave = fragTexCoord + vec2(sin(fragTexCoord.y * 12.0 + t * 3.0) * 0.04, 
                                          cos(fragTexCoord.x * 12.0 + t * 3.0) * 0.04);
        
        vec4 sample1 = texture(texAlbedo, uvWave);
        vec4 sample2 = texture(texAlbedo, uvWave * 2.0 + vec2(t * 0.1, -t * 0.1));
        vec3 tint = vec3(0.5 + 0.5 * sin(t), 0.7, 0.5 + 0.5 * cos(t));
        albedoTexColor = mix(sample1.rgb, sample2.rgb, 0.4) * tint;
    } else {
        albedoTexColor = texture(texAlbedo, fragTexCoord).rgb;
    }

    vec3 Kd = model_uniforms.albedo * albedoTexColor;
    vec3 Ks = model_uniforms.specular * texture(texSpecular, fragTexCoord).rgb;
    float shininess = max(model_uniforms.alpha, 1.0);

    // 1. Ambient (фоновое освещение не затеняется)
    vec3 totalColor = scene_uniforms.ambient_light * Kd;

    // 2. Directional Light (Солнце)
    if (length(scene_uniforms.directional_light_color) > 0.0) {
        vec3 L = normalize(-scene_uniforms.directional_light_direction);
        float diff = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float spec = 0.0;
        if (diff > 0.0) {
            spec = pow(max(dot(N, H), 0.0), shininess);
        }

        float shadow = 1.0;
        if (scene_uniforms.shadow_mode == 0) {
            shadow = calculateShadow(fragPosLightSpace, N, L);
        }

        totalColor += shadow * (diff * Kd + spec * Ks) * scene_uniforms.directional_light_color;
    }

    // 3. Point Lights
    for (uint i = 0u; i < scene_uniforms.point_light_count; ++i) {
        vec3 lightPos = point_lights[i].position.xyz;
        vec3 lightColor = point_lights[i].color.rgb * point_lights[i].color.w;

        vec3 toLight = lightPos - fragPosition;
        float dist = length(toLight);
        if (dist < 0.0001) continue;
        vec3 L = toLight / dist;

        float attenuation = 1.0 / max(dist * dist, 0.01);
        float diff = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float spec = 0.0;
        if (diff > 0.0) {
            spec = pow(max(dot(N, H), 0.0), shininess);
        }
        totalColor += (diff * Kd + spec * Ks) * lightColor * attenuation;
    }

    // 4. Spot Lights (Прожектор)
    for (uint i = 0u; i < scene_uniforms.spot_light_count; ++i) {
        vec3 lightPos = spot_lights[i].position.xyz;
        vec3 lightDir = normalize(spot_lights[i].direction.xyz);
        vec3 lightColor = spot_lights[i].color.rgb * spot_lights[i].color.w;

        vec3 toLight = lightPos - fragPosition;
        float dist = length(toLight);
        if (dist < 0.0001) continue;
        vec3 L = toLight / dist;

        float cosTheta = dot(-L, lightDir);
        float cosInner = spot_lights[i].angles.x;
        float cosOuter = spot_lights[i].angles.y;

        float spotIntensity = clamp((cosTheta - cosOuter) / max(cosInner - cosOuter, 0.0001), 0.0, 1.0);
        if (spotIntensity <= 0.0) continue;

        float attenuation = 1.0 / max(dist * dist, 0.01);
        float diff = max(dot(N, L), 0.0);
        vec3 H = normalize(L + V);
        float spec = 0.0;
        if (diff > 0.0) {
            spec = pow(max(dot(N, H), 0.0), shininess);
        }

        float shadow = 1.0;
        if (scene_uniforms.shadow_mode == 1 && i == 0u) {
            shadow = calculateShadow(fragPosLightSpace, N, L);
        }

        totalColor += shadow * (diff * Kd + spec * Ks) * lightColor * attenuation * spotIntensity;
    }

    // 5. Emissive (самосвечение)
    vec3 emissive = texture(texEmissive, fragTexCoord).rgb;
    totalColor += emissive;

    outColor = vec4(totalColor, 1.0);
}
