use async_openai::types::chat::{
    ChatCompletionRequestMessage, CreateChatCompletionRequestArgs
};
use backon::{ExponentialBuilder, Retryable};
use futures::{Stream, StreamExt};
use async_stream::stream;

pub fn chat_complete_stream(
    model: &str,
    system_prompt: Option<&str>,
    user_prompt: &str,
) -> impl Stream<Item = anyhow::Result<String>> {
    stream! {
        let client = async_openai::Client::new();
        let mut messages = Vec::new();

        if let Some(prompt) = system_prompt {
            messages.push(ChatCompletionRequestMessage::System(prompt.into()));
        }
        messages.push(ChatCompletionRequestMessage::User(user_prompt.into()));

        let request = CreateChatCompletionRequestArgs::default()
            .model(model)
            .messages(messages)
            .build()?;
        let mut stream = client.chat().create_stream(request).await?;

        while let Some(response) = stream.next().await {
            match response {
                Ok(chunk) => {
                    if let Some(content) = chunk.choices
                        .first()
                        .and_then(|choice| choice.delta.content.clone()) {
                        yield Ok(content);
                    }
                }
                Err(e) => {
                    yield Err(anyhow::anyhow!("Error in streaming response: {}", e));
                    break;
                }
            }
        }
    }
}

pub async fn chat_stream_with_retry(
    model: &str,
    system_prompt: Option<&str>,
    user_prompt: &str
) -> anyhow::Result<String> {
    let op = || async {
        let mut output = String::new();
        let mut s = chat_complete_stream(model, system_prompt, user_prompt);
        
        futures::pin_mut!(s);
        while let Some(result) = s.next().await {
            match result {
                Ok(content) => {
                    tracing::info!("Content: {content}");
                    output.push_str(&content);
                }
                Err(e) => {
                    tracing::error!("Error: {e}");
                    return Err(anyhow::anyhow!("Error in streaming response: {}", e));
                }   
            }
            
        } 
        Ok(output)
    };
    op.retry(ExponentialBuilder::default().with_max_times(3)).await
}