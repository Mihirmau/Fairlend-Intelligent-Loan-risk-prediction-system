import Markdown from "react-markdown";
import remarkGfm from "remark-gfm";

export default function Answer({ text }: { text: string }) {
  return (
    <div className="markdown">
      <Markdown
        remarkPlugins={[remarkGfm]}
        skipHtml
        disallowedElements={["img", "a", "input"]}
        unwrapDisallowed
      >
        {text}
      </Markdown>
    </div>
  );
}
