# ReMe 5 Roadmap

To ship ReMe 5 sooner, we left the Studio clients, some deployment tools, and the research and evaluation suites out of the initial release. We plan to bring them back gradually and develop two plugins that work together to help you review your day and follow up on unfinished tasks.

This roadmap describes how we expect people to use these features. The implementation details, release order, and timeline are still open.

## Studio and the Remy personal assistant

We plan to bring Studio back to the web, desktop, and mobile devices. In one place, you could chat with Remy, read project notes, check on background tasks, and respond to reminders.

Imagine you leave an experiment running overnight. The next morning, you could open Studio to see whether it finished, where the results are stored, and which errors need attention. You could ask Remy about a failed run and open the relevant logs to check the details.

## Plugins

We plan to make each plugin available to install and enable separately. The first two would work together. The daily summary would help you review progress across projects. You could then choose which items to track in the Todo plugin.

### Daily work summary plugin

A day's work often spans several projects and conversations. Using only the records you authorize it to read, the plugin would prepare a daily summary organized by project. It would cover completed work, open questions, and next steps. Each key conclusion would link back to the original record so you could check it.

A daily summary might look like this.

| Project | Completed today | Next steps |
| --- | --- | --- |
| Mail service | Reproduced the duplicate delivery and confirmed that both requests used the same message ID. | Add a test that retries after a timeout and checks that the recipient gets only one copy. |
| Documentation site | Fixed the alignment of the desktop navigation bar. | Check whether the search box still covers the page title on mobile. |

### Todo plugin

The Todo plugin would let you create tasks by project, record progress, link supporting evidence, and archive completed tasks.

Suppose you add the timeout retry test from the daily summary to your task list. The next day, the plugin finds a new conversation showing that the tests are in place but one case still fails. It could attach the failure report to the original task so you can see exactly what remains to be fixed.

## Deployment and maintenance

We plan to restore the deployment tools for Hugging Face Spaces and ModelScope Studio. We also plan to improve workspace backup and recovery, client packaging, automated testing, and the release process.

When you upgrade ReMe or move it to a new environment, we want you to know which data to save, how to restore your workspace, and how to verify that you can still access your notes and task history.

## Research and evaluation

We plan to gradually bring back memory benchmarks such as BEAM, LongMemEval, MemLens, and MobileMem, along with the scripts and scoring tools needed to run them. Later work will include experiments with automated optimization using HoMe, proactive assistance in π-Bench, tool memory, and context compression.

Our goal is to help researchers reproduce experiments with the same data and settings, compare results across versions, and trace failures to the stage where they occurred. Did the system record the relevant information, retrieve it when needed, and use it correctly in the answer?
