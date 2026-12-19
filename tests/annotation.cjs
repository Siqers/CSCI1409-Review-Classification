// Минимальная проверка поведения интерфейса с вымышленными строками в памяти.
const fs = require("node:fs"), vm = require("node:vm"), assert = require("node:assert");
class Elem {
  children = [];
  replaceChildren(...children){this.children = children}
  append(child){this.children.push(child)}
  setAttribute(k,v){this[k]=v}
  click(){if(!this.disabled)this.onclick()}
}
const store = new Map(), elements = {};
const el = name=>elements[name]??=new Elem();
const context = {
  document:{getElementById:el,createElement:()=>new Elem(),addEventListener:()=>{}},
  Option: Elem, localStorage:{getItem:k=>store.get(k), setItem:(k,v)=>store.set(k,v)}
};
const script = fs.readFileSync("Разметка.html","utf8").split("<script>")[1].split("</script>")[0];
const mock = script.replace(/"rows": \[.*?\], "labels":/, '"rows": [{"source":"demo","review_date":"","id":"S1","text":"Example, one"},{"source":"demo","review_date":"","id":"S2","text":"Two"}], "labels":');
assert.notEqual(mock,script);
function start(){let contextCopy;vm.runInNewContext(mock+'\ndownload=(name,content)=>{globalThis.result=content}', contextCopy={...context});return contextCopy}
start();
assert.ok(el("export").disabled);
el("lang").children[0].click();
assert.ok(el("next").disabled);
el("cats").children[2].click();
const app=start();
assert.equal(el("review").textContent,"Two");
el("lang").children[1].click();
el("cats").children[0].click();
el("export").click();
assert.ok(app.result.includes('"S1","Example, one","kk","delivery_service"'));
assert.ok(app.result.includes('"S2","Two","ru","wrong_item"'));
console.log("OK · выбор, автосохранение, возврат, выгрузка CSV")
