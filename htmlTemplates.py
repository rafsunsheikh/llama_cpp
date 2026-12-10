# Chat bubble styles adapted from Alejandro AO's ask-multiple-pdfs tutorial
# (https://github.com/alejandro-ao/ask-multiple-pdfs).
# The avatars are now plain letters drawn with CSS. Before, the user avatar
# was fetched from an outside image host, and the bot avatar pointed at a
# local file that Streamlit does not serve, so it never showed.
css = '''
<style>
.chat-message {
    padding: 1.5rem; border-radius: 0.5rem; margin-bottom: 1rem; display: flex
}
.chat-message.user {
    background-color: #2b313e
}
.chat-message.bot {
    background-color: #475063
}
.chat-message .avatar {
  width: 20%;
}
.chat-message .avatar span {
  display: inline-flex; align-items: center; justify-content: center;
  width: 56px; height: 56px; border-radius: 50%;
  background: #f0e6d2; color: #2b313e; font-weight: 700; font-family: sans-serif;
}
.chat-message .message {
  width: 80%;
  padding: 0 1.5rem;
  color: #fff;
}
</style>
'''

bot_template = '''
<div class="chat-message bot">
    <div class="avatar"><span>T5</span></div>
    <div class="message">{{MSG}}</div>
</div>
'''

user_template = '''
<div class="chat-message user">
    <div class="avatar"><span>You</span></div>
    <div class="message">{{MSG}}</div>
</div>
'''
