use std::path::Path;
use std::{error::Error, io};
use std::{fs, io::Write};

use ::futures::future::join_all;
use rig::OneOrMany;
use rig::completion::{CompletionModelDyn, CompletionRequest, ToolDefinition};
use rig::message::{Message, ToolCall, ToolResult, ToolResultContent};
use rig::providers::anthropic;
use rig::tool::{Tool, ToolDyn};
use rig::{client::CompletionClient, message::AssistantContent};
use schemars::JsonSchema;
use serde::Deserialize;

const MODEL_NAME: &str = anthropic::CLAUDE_4_SONNET;

struct CodekeshAgent {
    completion_model: Box<dyn CompletionModelDyn>,
    tools: Vec<Box<dyn ToolDyn>>,
}

impl CodekeshAgent {
    fn new() -> Self {
        let client = rig::providers::anthropic::Client::from_env();
        let model = client.completion_model(MODEL_NAME);
        let tools: Vec<Box<dyn ToolDyn>> = vec![
            Box::new(ReadFileTool),
            Box::new(ListFilesTool),
            Box::new(EditFileTool),
        ];

        Self {
            completion_model: Box::new(model),
            tools,
        }
    }

    fn get_user_message(&self) -> Result<String, Box<dyn Error>> {
        let mut line = String::new();
        std::io::stdin().read_line(&mut line)?;

        Ok(line.trim().to_string())
    }

    async fn run(&self) -> Result<(), Box<dyn Error>> {
        let mut conversation: Vec<rig::message::Message> = vec![];

        let mut should_get_user_input = true;

        loop {
            if should_get_user_input {
                loop {
                    print!("\u{001b}[94mYou\u{001b}[0m: ");
                    io::stdout().flush().unwrap();

                    let user_message = self.get_user_message()?;
                    if !user_message.trim().is_empty() {
                        conversation.push(Message::user(user_message));
                        break;
                    }
                }
            }

            let assistant_messages = self.run_inferrence(conversation.clone()).await?;
            conversation.extend(assistant_messages.iter().cloned().map(|msg| msg.into()));

            let mut tool_results: Vec<ToolResult> = vec![];
            for msg in assistant_messages.iter() {
                match msg {
                    AssistantContent::Text(text) => {
                        println!("\u{001b}[92mCodekesh\u{001b}[0m: {}", text);
                    }
                    AssistantContent::ToolCall(tool_call) => {
                        let tool_result = self.execute_tool(tool_call.clone()).await;
                        tool_results.push(tool_result);
                    }

                    AssistantContent::Reasoning(_reasoning) => {
                        panic!("Reasoning is not supported.")
                    }
                }
            }

            if tool_results.is_empty() {
                should_get_user_input = true;
            } else {
                should_get_user_input = false;
                conversation.extend(tool_results.iter().cloned().map(|tr| tr.into()));
            }
        }
    }

    async fn run_inferrence(
        &self,
        conversation: Vec<Message>,
    ) -> Result<OneOrMany<AssistantContent>, Box<dyn Error>> {
        let tools: Vec<ToolDefinition> = join_all(
            self.tools
                .iter()
                .map(|t| t.definition("".to_string()))
                .collect::<Vec<_>>(),
        )
        .await;

        let request = CompletionRequest {
            chat_history: OneOrMany::many(conversation)?,
            tools,
            preamble: None,
            documents: vec![],
            temperature: None,
            max_tokens: None,
            tool_choice: None,
            additional_params: None,
        };

        let result = self.completion_model.completion(request).await?;

        Ok(result.choice)
    }

    async fn execute_tool(&self, tool_call: ToolCall) -> ToolResult {
        let maybe_tool = self
            .tools
            .iter()
            .find(|tool| tool.name() == tool_call.function.name);

        let content = match maybe_tool {
            Some(tool) => {
                println!(
                    "\u{001b}[92mtool\u{001b}[0m: {}({})",
                    tool_call.function.name,
                    tool_call
                        .function
                        .arguments
                        .to_string()
                        .chars()
                        .take(50)
                        .collect::<String>()
                );

                match tool.call(tool_call.function.arguments.to_string()).await {
                    Ok(output) => output,
                    Err(err) => format!("Tool call error: {}", err),
                }
            }
            None => "Tool not found".to_string(),
        };

        ToolResult {
            id: tool_call.id,
            call_id: tool_call.call_id,
            content: OneOrMany::one(ToolResultContent::Text(content.into())),
        }
    }
}

struct ListFilesTool;
#[derive(Deserialize, JsonSchema)]
struct ListFilesArgs {
    /// The relative path of a directory in the working directory.
    path: String,
}

#[derive(Debug, thiserror::Error)]
#[error("List files error")]
struct ListFilesError;

impl Tool for ListFilesTool {
    const NAME: &str = "list_files";

    type Error = ListFilesError;
    type Args = ListFilesArgs;
    type Output = String;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Lists the files in a directory given its relative path.".to_string(),
            parameters: schemars::schema_for!(ListFilesArgs).to_value(),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let path = Path::new(&args.path);

        match (path.exists(), path.is_dir()) {
            (false, _) => Ok("Path does not exist".to_string()),
            (true, false) => Ok("Path is not a directory".to_string()),
            (true, true) => {
                let mut file_list = String::new();
                let entries = fs::read_dir(path).map_err(|_| ListFilesError)?;

                for entry in entries {
                    let entry = entry.map_err(|_| ListFilesError)?;
                    let file_name = if entry.path().is_dir() {
                        format!("{}/", entry.file_name().to_string_lossy())
                    } else {
                        entry.file_name().to_string_lossy().to_string()
                    };
                    file_list.push_str(&format!("{}\n", &file_name.as_str()));
                }

                Ok(file_list)
            }
        }
    }
}

struct ReadFileTool;

#[derive(Deserialize, JsonSchema)]
struct ReadFileArgs {
    /// The relative path of a file in the working directory.
    path: String,
}

#[derive(Debug, thiserror::Error)]
#[error("Math error")]
struct ReadFileError;

impl Tool for ReadFileTool {
    const NAME: &str = "read_file";

    type Error = ReadFileError;
    type Args = ReadFileArgs;
    type Output = String;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Reads the contents of a file given its relative path.".to_string(),
            parameters: schemars::schema_for!(ReadFileArgs).to_value(),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let content = fs::read_to_string(args.path).map_err(|_| ReadFileError)?;
        Ok(content)
    }
}

struct EditFileTool;

#[derive(Deserialize, JsonSchema)]

struct EditFileArgs {
    /// The relative path of the file to edit.
    path: String,
    /// The exact content to find and replace. Must exist exactly once in the file.
    old_content: String,
    /// The new content to replace the old content with. Use empty string to delete.
    new_content: String,
}

#[derive(Debug, thiserror::Error)]
#[error("Edit files error: {0}")]
struct EditFileError(pub String);

impl Tool for EditFileTool {
    const NAME: &str = "edit_file";

    type Error = EditFileError;
    type Args = EditFileArgs;
    type Output = String;

    async fn definition(&self, _prompt: String) -> ToolDefinition {
        ToolDefinition {
            name: Self::NAME.to_string(),
            description: "Edits a file by replacing exact content. The old_content must exist exactly once in the file to avoid ambiguity. If the file specified with path doesn't exist, it will be created.".to_string(),
            parameters: schemars::schema_for!(EditFileArgs).to_value(),
        }
    }

    async fn call(&self, args: Self::Args) -> Result<Self::Output, Self::Error> {
        let path = Path::new(&args.path);

        if !path.exists() {
            if let Some(parent) = path.parent() {
                fs::create_dir_all(parent).map_err(|e| {
                    EditFileError(format!("Failed to create parent directories: {}", e))
                })?;
            }

            fs::write(path, &args.new_content)
                .map_err(|e| EditFileError(format!("Failed to create file: {}", e)))?;
            let lines_added = args.new_content.lines().count();
            return Ok(format!(
                "File '{}' created. Added {} line(s).",
                args.path, lines_added
            ));
        }

        let content = fs::read_to_string(path).map_err(|e| EditFileError(e.to_string()))?;

        let occurrences = content.matches(&args.old_content).count();

        match occurrences {
            0 => Err(EditFileError("Old content not found in file.".to_string())),
            1 => {
                let new_content = content.replace(&args.old_content, &args.new_content);

                fs::write(path, &new_content).map_err(|e| EditFileError(e.to_string()))?;

                let lines_removed = args.old_content.lines().count();
                let lines_added = args.new_content.lines().count();

                Ok(format!(
                    "Successfully edited {}. Replaced {} line(s) with {} line(s).",
                    args.path, lines_removed, lines_added
                ))
            }
            n => Err(EditFileError(format!(
                "Old content found {} times in file. Expected exactly once.",
                n
            ))),
        }
    }
}

#[tokio::main]
async fn main() {
    CodekeshAgent::new().run().await.expect("Agent run failed");
}
