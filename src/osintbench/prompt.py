import verifiers.v1 as vf

from osintbench.case import Case
from osintbench.images import ImageDir

SYSTEM_PROMPT = """You are working an OSINT case. You get the case evidence (a description and any images) and one or more tasks about it. Answer every task.

How to work:
- Start with your first read of the evidence: what you think the answer is and why. Then plan, then research.
- Explore all of the evidence in detail. Search the web and visit the pages you find, reverse image search the case images, read their EXIF data, geocode place names, query OpenStreetMap through Overpass, and compare Street View against the photos.
- Reverse image matches are often similar pictures, not the same one. View a match and compare it with the case image before you treat it as evidence, and drop it if they clearly differ.
- Keep Overpass queries small (under about 100 results) so they don't time out. A query that finds nothing does not prove the feature is absent.
- Use as many tool calls as you need. Weigh your intuition against the evidence; search results can lead you astray.

Always answer every task, even when you are unsure. A guess can earn partial credit. "Unable to determine" earns none."""


def case_text(case: Case) -> str:
    info = [case.info, ""] if case.info else []
    images = (
        [f"Images (tools that take an image want one of these names): {', '.join(case.image_files)}", ""]
        if case.image_files
        else []
    )
    tasks = [f'Task "{q.id}" ({q.kind}): {q.prompt}' for q in case.questions]
    shape = ", ".join(f'"{q.id}": {q.answer_shape}' for q in case.questions)
    rules = [f"- {instruction}" for instruction in dict.fromkeys(q.instruction for q in case.questions)]
    return "\n".join(
        [
            *info,
            *images,
            "Tasks:",
            *tasks,
            "",
            "End your reply with your final answer: one ```json block whose keys are the task ids "
            "and whose values have the shape of each task's type:",
            "",
            "{" + shape + "}",
            "",
            *rules,
            "",
            "Only the last ```json block in your reply is read. A task missing from it, or with a "
            "value of the wrong shape, counts as unanswered and scores 0.",
        ]
    )


def user_message(case: Case, images: ImageDir) -> vf.UserMessage:
    return vf.UserMessage(
        content=[
            vf.TextContentPart(text=case_text(case)),
            *(
                vf.ImageUrlContentPart(image_url=vf.ImageUrlSource(url=images.data_url(name)))
                for name in case.image_files
            ),
        ]
    )
