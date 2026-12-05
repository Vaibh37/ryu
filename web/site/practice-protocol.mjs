// A narrow, bounded public-fixture protocol. It is NOT an authenticated verdict.
const MAX_CASES=32, MAX_CODE=64000, MAX_JSON=192_000, MAX_DEPTH=24, MAX_ITEMS=32_768;
function record(x){return x!==null&&typeof x==="object"&&!Array.isArray(x)&&(Object.getPrototypeOf(x)===Object.prototype||Object.getPrototypeOf(x)===null);}
function jsonValue(root,maxChars=MAX_JSON){
  let items=0, chars=0;
  const visit=(x,depth)=>{
    if(++items>MAX_ITEMS||depth>MAX_DEPTH)throw new Error("JSON structure exceeds limit");
    if(x===null||typeof x==="boolean")return;
    if(typeof x==="number"){
      if(!Number.isFinite(x)||(Number.isInteger(x)&&!Number.isSafeInteger(x)))throw new Error("Unsupported JSON number");
      return;
    }
    if(typeof x==="string"){chars+=x.length;if(chars>maxChars)throw new Error("JSON text exceeds limit");return;}
    if(Array.isArray(x)){
      if(x.length>MAX_ITEMS)throw new Error("JSON array exceeds limit");
      for(const item of x)visit(item,depth+1);
      return;
    }
    if(!record(x))throw new Error("Expected JSON value");
    for(const key of Object.keys(x)){chars+=key.length;if(chars>maxChars)throw new Error("JSON text exceeds limit");visit(x[key],depth+1);}
  };
  visit(root,0);
  const encoded=JSON.stringify(root);
  if(encoded.length>maxChars)throw new Error("JSON exceeds limit");
  return JSON.parse(encoded);
}
export function validatePractice(request){
  if(!record(request)||typeof request.code!=="string"||request.code.length>MAX_CODE||
     typeof request.functionName!=="string"||!/^[_A-Za-z]\w{0,127}$/.test(request.functionName)||
     !Array.isArray(request.examples)||request.examples.length<1||request.examples.length>MAX_CASES)
    throw new Error("Invalid public practice request");
  const examples=request.examples.map(c=>{
    if(!record(c)||!Array.isArray(c.args))throw new Error("Expected positional arguments");
    return {args:c.args,expected:c.expected===undefined?null:c.expected};
  });
  return {code:request.code,functionName:request.functionName,examples:jsonValue(examples)};
}
export function equal(actual, expected){
  if(typeof actual==="number"&&typeof expected==="number"){
    if(!Number.isFinite(actual)||!Number.isFinite(expected))return false;
    if(Number.isInteger(expected)){
      if(!Number.isSafeInteger(expected))return false;
      if(Number.isInteger(actual))return Number.isSafeInteger(actual)&&actual===expected;
      const ulp=Math.pow(2,Math.floor(Math.log2(Math.abs(expected)||Number.MIN_VALUE))-52);
      return Math.abs(actual-expected)<=Math.min(.25,Math.max(1e-8,4*ulp));
    }
    return Math.abs(actual-expected)<=1e-8+1e-7*Math.abs(expected);
  }
  if(Array.isArray(actual)&&Array.isArray(expected))return actual.length===expected.length&&actual.every((v,i)=>equal(v,expected[i]));
  if(record(actual)&&record(expected)){
    const keys=Object.keys(expected);
    return Object.keys(actual).length===keys.length&&keys.every(k=>Object.hasOwn(actual,k)&&equal(actual[k],expected[k]));
  }
  return actual===expected;
}
// Reconstruct messages; do not relay arbitrary worker objects to the parent.
export function sanitizePracticeMessage(message,request){
  if(!record(message))throw new Error("Invalid runner message");
  if(message.type==="ready")return {type:"ready",backend:message.backend==="simd128"?"simd128":"scalar"};
  if(message.type==="error"&&typeof message.error==="string")return {type:"error",error:message.error.slice(0,4000)};
  if(message.type!=="result"||!Array.isArray(message.results)||message.results.length!==request.examples.length||
     !Number.isFinite(message.elapsedMs)||message.elapsedMs<0||message.elapsedMs>120000)
    throw new Error("Invalid runner result");
  const results=message.results.map((r,i)=>{
    if(!record(r)||r.index!==i+1)throw new Error("Invalid test result");
    const expected=request.examples[i].expected;
    if(typeof r.error==="string")return {index:i+1,passed:false,expected,error:r.error.slice(0,4000)};
    const actual=jsonValue(r.actual,16000);
    return {index:i+1,passed:equal(actual,expected),expected,actual};
  });
  // Limit the aggregate response too; its size is independent of worker claims.
  return {type:"result",results:jsonValue(results,MAX_JSON),
    stdout:typeof message.stdout==="string"?message.stdout.slice(0,8000):"",
    stderr:typeof message.stderr==="string"?message.stderr.slice(0,8000):"",
    elapsedMs:Math.round(message.elapsedMs)};
}
