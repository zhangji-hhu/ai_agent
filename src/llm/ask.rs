use async_openai::error::OpenAIError;
use async_openai::types::chat::{
    ChatCompletionRequestMessage, ChatCompletionRequestUserMessageArgs,
    CreateChatCompletionRequestArgs, ResponseFormat, ResponseFormatJsonSchema,
};
use backon::{ExponentialBuilder, Retryable};
use schemars::JsonSchema;
use serde::de::DeserializeOwned;
use serde_json::{Map, Value};

/// OpenAI 的 strict JSON Schema 模式对 object 节点有两条额外要求，
/// `schemars::schema_for!()` 默认都不满足，需要在发请求前手动修补：
///
/// 1. 必须显式声明 `"additionalProperties": false`。
/// 2. `"required"` 必须包含 `properties` 里的每一个键——strict 模式
///    没有“可选属性”的概念；`Option<T>` 字段本该用
///    `"type": ["T", "null"]`（nullable）来表达“可能为空”，而不是
///    把它从 required 里去掉。schemars 默认走的是后一种写法，
///    所以这里连带把 required 也强制补全。
fn enforce_strict_json_schema(schema: &mut Value) -> anyhow::Result<()> {
    match schema {
        Value::Object(map) => {
            if is_object_schema(map) {
                // strict 模式要求对象的所有 key 都显式声明、且不允许额外 key。
                // schemars 对 HashMap/BTreeMap 这类“任意 key”的 map 会生成
                // 非布尔的 additionalProperties（value schema）；这种结构在
                // strict 模式下无法原样表达，直接报错比悄悄覆盖成 false 更安全。
                if let Some(additional) = map.get("additionalProperties")
                    && !additional.is_boolean()
                {
                    anyhow::bail!(
                        "strict JSON Schema does not support map objects with arbitrary keys; use a fixed struct field or Vec<(K, V)> instead"
                    );
                }
                if map.contains_key("patternProperties") {
                    anyhow::bail!(
                        "strict JSON Schema does not support patternProperties; use a fixed struct field instead"
                    );
                }

                map.insert("additionalProperties".to_string(), Value::Bool(false));

                // strict 模式没有“可选属性”：所有 properties 都放进 required。
                // 空对象也显式写 required: []，避免某些校验器认为 required 缺失。
                let all_keys: Vec<Value> = match map.get("properties") {
                    Some(Value::Object(properties)) => properties
                        .keys()
                        .map(|key| Value::String(key.clone()))
                        .collect(),
                    _ => Vec::new(),
                };
                map.insert("required".to_string(), Value::Array(all_keys));
            }

            for value in map.values_mut() {
                enforce_strict_json_schema(value)?;
            }
        }
        Value::Array(items) => {
            for item in items {
                enforce_strict_json_schema(item)?;
            }
        }
        _ => {}
    }

    Ok(())
}

/// `schemars` 对 `Option<T>` 会生成 `"type": ["string", "null"]`；
/// 这里也兼容 `"type": ["object", "null"]` 这种写法。
fn is_object_schema(map: &Map<String, Value>) -> bool {
    match map.get("type") {
        Some(Value::String(kind)) => kind == "object",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "object"),
        _ => false,
    }
}

/// 为 `T` 生成一份满足 OpenAI strict 模式要求的 JSON Schema。
///
/// 除了让 `ask_structured` 直接复用之外，也方便在测试/示例里检查
/// 生成的 schema 是否真的满足 strict 模式的约束。
pub fn strict_json_schema<T: JsonSchema>() -> anyhow::Result<Value> {
    let schema = schemars::schema_for!(T);
    let mut schema_json = serde_json::to_value(&schema)?;
    enforce_strict_json_schema(&mut schema_json)?;
    Ok(schema_json)
}

/// 发送一次普通文本请求并返回模型输出。
pub async fn ask_text(model: &str, prompt: &str) -> anyhow::Result<String> {
    let client = async_openai::Client::new();
    let messages: Vec<ChatCompletionRequestMessage> = vec![
        ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()?
            .into(),
    ];

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(messages)
        .build()?;

    let response = (|| async { client.chat().create(request.clone()).await })
        .retry(ExponentialBuilder::default().with_max_times(3))
        .when(is_retryable)
        .await?;

    let message = response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No choices in response"))?
        .message;

    if let Some(refusal) = message.refusal {
        anyhow::bail!("Model refused to answer: {refusal}");
    }

    message
        .content
        .ok_or_else(|| anyhow::anyhow!("No content in response"))
}

fn is_retryable(error: &OpenAIError) -> bool {
    match error {
        OpenAIError::Reqwest(_) => true,
        OpenAIError::ApiError(api) => matches!(
            api.api_error.r#type.as_deref(),
            Some("rate_limit_exceeded" | "server_error")
        ),
        _ => false,
    }
}

/// 让模型严格按 `T` 的 JSON Schema 输出结构化结果。
///
/// 使用 OpenAI 的 `response_format: json_schema` + `strict: true` 模式，
/// 并自动修补 schemars 生成的 schema，让可选字段在 strict 模式下仍然合法。
pub async fn ask_structured<T>(model: &str, prompt: &str) -> anyhow::Result<T>
where
    T: JsonSchema + DeserializeOwned,
{
    let client = async_openai::Client::new();
    let schema_json = strict_json_schema::<T>()?;

    let messages: Vec<ChatCompletionRequestMessage> = vec![
        ChatCompletionRequestUserMessageArgs::default()
            .content(prompt)
            .build()?
            .into(),
    ];

    let request = CreateChatCompletionRequestArgs::default()
        .model(model)
        .messages(messages)
        .response_format(ResponseFormat::JsonSchema {
            json_schema: ResponseFormatJsonSchema {
                name: "structured_output".to_string(),
                description: None,
                schema: schema_json,
                strict: Some(true),
            },
        })
        .build()?;

    let response = (|| async { client.chat().create(request.clone()).await })
        .retry(ExponentialBuilder::default().with_max_times(3))
        .when(is_retryable)
        .await?;

    let message = response
        .choices
        .into_iter()
        .next()
        .ok_or_else(|| anyhow::anyhow!("No choices in response"))?
        .message;

    if let Some(refusal) = message.refusal {
        anyhow::bail!("Model refused to answer: {refusal}");
    }

    let content = message
        .content
        .ok_or_else(|| anyhow::anyhow!("No content in response"))?;

    serde_json::from_str(&content).map_err(|error| {
        anyhow::anyhow!(
            "Failed to parse structured response as JSON: {error}; raw content: {content}"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::Deserialize;

    #[derive(Debug, JsonSchema)]
    #[allow(dead_code)]
    struct Nested {
        value: String,
    }

    #[derive(Debug, JsonSchema)]
    #[allow(dead_code)]
    struct Sample {
        name: String,
        note: Option<String>,
        nested: Nested,
        tags: Vec<String>,
    }

    #[derive(Debug, JsonSchema, Deserialize)]
    #[allow(dead_code)]
    struct StrictResponse {
        decision: String,
        reason: String,
    }

    #[test]
    fn strict_schema_marks_objects_and_requires_all_properties() {
        let schema = strict_json_schema::<Sample>().expect("schema should serialize");

        let root = schema.as_object().expect("root schema should be an object");
        assert_eq!(
            root.get("additionalProperties").and_then(Value::as_bool),
            Some(false)
        );

        let required: Vec<&str> = root["required"]
            .as_array()
            .expect("required should be an array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        for field in ["name", "note", "nested", "tags"] {
            assert!(required.contains(&field), "required should contain {field}");
        }

        // Option<T> 必须被表达成 nullable，而不是从 required 里移除。
        let note_type = root["properties"]["note"]["type"]
            .as_array()
            .expect("nullable field should have an array of types");
        assert!(note_type.iter().any(|kind| kind == "string"));
        assert!(note_type.iter().any(|kind| kind == "null"));

        // 嵌套对象也要递归修补。schemars 默认会把嵌套结构放进 `$defs`
        // 并用 `$ref` 引用，所以检查前先跟着引用找到真正要修补的节点；
        // 如果换成了内联 schema（没有 `$ref`）也能直接检查。
        let nested_ref = root["properties"]["nested"]["$ref"].as_str();
        let nested = match nested_ref {
            Some(reference) => {
                let def_name = reference
                    .strip_prefix("#/$defs/")
                    .expect("nested $ref should point into $defs");
                schema["$defs"]
                    .get(def_name)
                    .unwrap_or_else(|| panic!("missing $defs entry for {def_name}"))
            }
            None => &root["properties"]["nested"],
        };
        assert_eq!(
            nested.get("additionalProperties").and_then(Value::as_bool),
            Some(false),
            "nested object must set additionalProperties=false"
        );
        assert_eq!(
            nested["required"],
            serde_json::json!(["value"]),
            "nested object must require all its properties"
        );
    }

    #[test]
    fn strict_schema_for_simple_objects_has_no_optional_keys() {
        let schema = strict_json_schema::<StrictResponse>().expect("schema should serialize");
        assert_eq!(
            schema.get("additionalProperties").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(
            schema["required"],
            serde_json::json!(["decision", "reason"])
        );
    }

    #[test]
    fn strict_schema_for_empty_struct_still_sets_required_array() {
        #[derive(Debug, JsonSchema)]
        #[allow(dead_code)]
        struct Empty {}

        let schema = strict_json_schema::<Empty>().expect("schema should serialize");
        assert_eq!(
            schema.get("additionalProperties").and_then(Value::as_bool),
            Some(false)
        );
        assert_eq!(schema["required"], serde_json::json!([]));
    }

    #[test]
    fn strict_schema_rejects_arbitrary_key_maps_instead_of_corrupting_them() {
        #[derive(Debug, JsonSchema)]
        #[allow(dead_code)]
        struct WithMap {
            values: std::collections::HashMap<String, String>,
        }

        let err = strict_json_schema::<WithMap>()
            .expect_err("map schemas cannot be represented in OpenAI strict mode");
        assert!(
            err.to_string().contains("map objects with arbitrary keys"),
            "unexpected error: {err}"
        );
    }
}
