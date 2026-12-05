import {loadPyodide} from "./vendor/pyodide/pyodide.mjs";
import {installPracticeWorker} from "./practice-core.mjs";
installPracticeWorker(loadPyodide,new URL("./vendor/pyodide/",import.meta.url).href);
